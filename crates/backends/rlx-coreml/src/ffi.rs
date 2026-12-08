// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// CoreML.framework through objc2 (Apple platforms only): load (compiling
// and caching the .mlmodelc), predict, and the compute plan.

use std::ffi::CString;
use std::path::Path;
use std::sync::mpsc;

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AllocAnyThread, ClassType, Message, available};
use objc2_core_ml::{
    MLCPUComputeDevice, MLComputePlan, MLComputeUnits, MLDictionaryFeatureProvider,
    MLFeatureProvider, MLFeatureValue, MLGPUComputeDevice, MLModel, MLModelConfiguration,
    MLMultiArray, MLMultiArrayDataType, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSError, NSFileManager, NSNumber, NSObjectProtocol, NSString, NSURL,
    NSUUID,
};

use crate::{CoremlError, Result};

fn runtime(what: &str, e: Option<&NSError>) -> CoremlError {
    let msg = e.map_or_else(
        || "unknown error".to_string(),
        |e| e.localizedDescription().to_string(),
    );
    CoremlError::Runtime(format!("{what}: {msg}"))
}

/// The compute-unit policy for code `cu` (see [`crate::ComputeUnits::code`]).
fn compute_units(cu: i32) -> MLComputeUnits {
    match cu {
        1 => MLComputeUnits::CPUOnly,
        2 => MLComputeUnits::CPUAndGPU,
        3 => MLComputeUnits::CPUAndNeuralEngine,
        _ => MLComputeUnits::All,
    }
}

fn config(cu: i32) -> Retained<MLModelConfiguration> {
    // SAFETY: a new configuration, then a plain setter.
    unsafe {
        let config = MLModelConfiguration::new();
        config.setComputeUnits(compute_units(cu));
        config
    }
}

fn file_url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

/// The model at `url` (a .mlmodelc), loaded; `None` when it fails to,
/// whether by an error or a thrown exception (a stale or
/// version-incompatible cache throws).
fn load_compiled(url: &NSURL, config: &MLModelConfiguration) -> Option<Retained<MLModel>> {
    // SAFETY: a URL and a configuration; an exception is caught, not let
    // unwind through Rust.
    objc2::exception::catch(std::panic::AssertUnwindSafe(|| unsafe {
        MLModel::modelWithContentsOfURL_configuration_error(url, config).ok()
    }))
    .ok()
    .flatten()
}

/// An owned, loaded CoreML model.
pub struct CoremlModel {
    model: Retained<MLModel>,
    /// The .mlmodelc it was loaded from (for MLComputePlan).
    compiled: Retained<NSURL>,
    compute_units: i32,
}

// SAFETY: MLModel is thread-safe for prediction; access is serialised
// through `&mut self` on the executable anyway. The URL is immutable.
unsafe impl Send for CoremlModel {}

impl CoremlModel {
    /// Compile + load the `.mlpackage` at `path` with the given compute
    /// unit policy code (see [`crate::ComputeUnits::code`]).
    ///
    /// `cache_path`, when set, is a `.mlmodelc` location reused across
    /// loads — a present cache skips the (expensive) compile.
    pub fn load(path: &Path, compute_units: i32, cache_path: Option<&Path>) -> Result<Self> {
        autoreleasepool(|_| {
            let fm = NSFileManager::defaultManager();
            let config = config(compute_units);
            let cache = cache_path
                .filter(|p| !p.as_os_str().is_empty())
                .map(file_url);

            // Try the cached .mlmodelc first. A stale or version-incompatible
            // cache must NOT permanently break loading — if it fails to load,
            // drop it and recompile from the .mlpackage.
            if let Some(cache) = cache.as_deref() {
                if cache_path.is_some_and(Path::exists) {
                    if let Some(model) = load_compiled(cache, &config) {
                        return Ok(Self {
                            model,
                            compiled: cache.retain(),
                            compute_units,
                        });
                    }
                    let _ = fm.removeItemAtURL_error(cache); // discard the bad cache entry
                }
            }

            // Cache miss / invalid cache → compile from the .mlpackage, persist, load.
            // SAFETY: a file URL.
            #[allow(deprecated)]
            let tmp = unsafe { MLModel::compileModelAtURL_error(&file_url(path)) }
                .map_err(|e| runtime("CoreML load failed", Some(&e)))?;
            let mut compiled = tmp.clone();
            if let (Some(cache), Some(cache_path)) = (cache.as_deref(), cache_path) {
                // Persist the compiled model to the cache (best-effort). The
                // cache key is a content hash, so several threads / processes
                // compiling the same model race for one entry: copy into a
                // private staging directory and rename(2) it into place, so a
                // reader never sees a half-written .mlmodelc (which it would
                // discard as invalid, deleting it under the writer). If
                // another writer won, keep our compiled copy.
                if let Some(dir) = cache_path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                    let name = cache_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let staging = dir.join(format!(
                        ".{name}.{}.{}",
                        std::process::id(),
                        NSUUID::UUID().UUIDString()
                    ));
                    if fm
                        .copyItemAtURL_toURL_error(&tmp, &file_url(&staging))
                        .is_ok()
                    {
                        if std::fs::rename(&staging, cache_path).is_ok() {
                            compiled = cache.retain();
                        } else {
                            let _ = std::fs::remove_dir_all(&staging);
                        }
                    }
                }
            }
            // SAFETY: a URL and a configuration.
            let model =
                unsafe { MLModel::modelWithContentsOfURL_configuration_error(&compiled, &config) }
                    .map_err(|e| runtime("CoreML load failed", Some(&e)))?;
            Ok(Self {
                model,
                compiled,
                compute_units,
            })
        })
    }

    /// Run one prediction. `inputs`/`outputs` are `(feature_name, shape,
    /// buffer)` tuples; output buffers are written in place and must be
    /// pre-sized to the expected element count. Input buffers may be f32
    /// or f16 (`half::f16` bit patterns) per `dtypes` (`1` = f16).
    pub fn predict(
        &mut self,
        inputs: &[(CString, Vec<i64>, &[u8], i32)],
        outputs: &mut [(CString, &mut [f32])],
    ) -> Result<()> {
        autoreleasepool(|_| {
            let mut names: Vec<Retained<NSString>> = Vec::with_capacity(inputs.len());
            let mut values: Vec<Retained<AnyObject>> = Vec::with_capacity(inputs.len());
            for (name, shape, data, dtype) in inputs {
                let f16 = *dtype == 1;
                let dims: Vec<Retained<NSNumber>> =
                    shape.iter().map(|&s| NSNumber::new_i64(s)).collect();
                let count: usize = shape.iter().map(|&s| s as usize).product();
                let bytes = count * if f16 { 2 } else { 4 };
                if data.len() < bytes {
                    return Err(CoremlError::Runtime(format!(
                        "CoreML predict failed (1): input {name:?} has {} bytes, its shape {bytes}",
                        data.len()
                    )));
                }
                let kind = if f16 {
                    MLMultiArrayDataType::Float16
                } else {
                    MLMultiArrayDataType::Float32
                };
                // SAFETY: a shape and a data type; then `bytes` bytes copied
                // into the array's own (dense, as just made) buffer.
                let arr = unsafe {
                    let arr = MLMultiArray::initWithShape_dataType_error(
                        MLMultiArray::alloc(),
                        &NSArray::from_retained_slice(&dims),
                        kind,
                    )
                    .map_err(|e| runtime("CoreML predict failed (1)", Some(&e)))?;
                    #[allow(deprecated)]
                    let dst = arr.dataPointer().as_ptr().cast::<u8>();
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, bytes);
                    arr
                };
                names.push(NSString::from_str(&name.to_string_lossy()));
                // SAFETY: an array.
                values.push(Retained::into_super(Retained::into_super(unsafe {
                    MLFeatureValue::featureValueWithMultiArray(&arr)
                })));
            }
            let keys: Vec<&NSString> = names.iter().map(|n| &**n).collect();
            let feats = NSDictionary::from_retained_objects(&keys, &values);
            // SAFETY: a dictionary of names to feature values.
            let provider = unsafe {
                MLDictionaryFeatureProvider::initWithDictionary_error(
                    MLDictionaryFeatureProvider::alloc(),
                    &feats,
                )
            }
            .map_err(|e| runtime("CoreML predict failed (2)", Some(&e)))?;
            // SAFETY: the provider as the features.
            let result = unsafe {
                self.model
                    .predictionFromFeatures_error(ProtocolObject::from_ref(&*provider))
            }
            .map_err(|e| runtime("CoreML predict failed (3)", Some(&e)))?;

            for (name, out) in outputs.iter_mut() {
                let key = NSString::from_str(&name.to_string_lossy());
                // SAFETY: plain getters on CoreML's result.
                let arr = unsafe {
                    result
                        .featureValueForName(&key)
                        .and_then(|fv| fv.multiArrayValue())
                }
                .ok_or_else(|| {
                    CoremlError::Runtime(format!(
                        "CoreML predict failed (4): missing output '{key}'"
                    ))
                })?;
                copy_out(&arr, out);
            }
            Ok(())
        })
    }

    /// Query per-device op counts `{cpu, gpu, ane, unknown}` via
    /// MLComputePlan. Returns `None` when the OS is too old to support it.
    pub fn compute_plan(&mut self) -> Option<[i32; 4]> {
        if !available!(macos = 14.4, ios = 17.4, tvos = 17.4, visionos = 1.1, ..) {
            return None;
        }
        autoreleasepool(|_| {
            // MLComputePlan loads asynchronously; wait for it, since
            // callers want a synchronous probe.
            let (tx, rx) = mpsc::channel();
            let done = RcBlock::new(move |plan: *mut MLComputePlan, _e: *mut NSError| {
                // SAFETY: CoreML hands a plan (or nil) it owns: retained here.
                let _ = tx.send(unsafe { Retained::retain(plan) });
            });
            // SAFETY: a URL, a configuration and a block CoreML copies.
            unsafe {
                MLComputePlan::loadContentsOfURL_configuration_completionHandler(
                    &self.compiled,
                    &config(self.compute_units),
                    &done,
                )
            };
            let plan = rx.recv().ok().flatten()?;
            // SAFETY: plain getters on the plan's structure.
            let ops = unsafe {
                let program = plan.modelStructure().program()?;
                let main = program
                    .functions()
                    .objectForKey(&NSString::from_str("main"))?;
                main.block().operations()
            };

            // RLX_COREML_PLAN_OPS=1: also print, per operator, how many ops land
            // on each device and the estimated cost share of each device.
            let dump = rlx_ir::env::var("RLX_COREML_PLAN_OPS").is_some_and(|v| v.starts_with('1'));
            let mut per = std::collections::BTreeMap::<String, i32>::new();
            let mut counts = [0i32; 4];
            let mut cost = [0f64; 4];
            const NAMES: [&str; 4] = ["cpu", "gpu", "ane", "none"];
            for op in ops.iter() {
                // SAFETY: plain getters on the plan, for one of its operations.
                let usage = unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) };
                let d = usage.as_ref().map_or(3, |u| {
                    // SAFETY: a plain getter.
                    let dev = unsafe { u.preferredComputeDevice() };
                    if dev.isKindOfClass(MLCPUComputeDevice::class()) {
                        0
                    } else if dev.isKindOfClass(MLGPUComputeDevice::class()) {
                        1
                    } else if dev.isKindOfClass(MLNeuralEngineComputeDevice::class()) {
                        2
                    } else {
                        3
                    }
                });
                counts[d] += 1;
                if dump && usage.is_some() {
                    // SAFETY: plain getters on the operation and the plan.
                    let (op_name, c) = unsafe {
                        (
                            op.operatorName().to_string(),
                            plan.estimatedCostOfMLProgramOperation(&op),
                        )
                    };
                    *per.entry(format!("{op_name} {}", NAMES[d])).or_default() += 1;
                    // SAFETY: a plain getter.
                    let weight = c.as_ref().map(|c| unsafe { c.weight() });
                    cost[d] += weight.unwrap_or(0.0);
                    if d == 0 && rlx_ir::env::var_os("RLX_COREML_PLAN_CPU_NAMES").is_some() {
                        // SAFETY: plain getters.
                        let out =
                            unsafe { op.outputs().firstObject().map(|o| o.name().to_string()) };
                        eprintln!(
                            "[coreml-plan] cpu op {op_name} -> {} (cost {:.4})",
                            out.as_deref().unwrap_or("?"),
                            weight.unwrap_or(-1.0)
                        );
                    }
                }
            }
            if dump {
                for (key, n) in &per {
                    eprintln!("[coreml-plan] {n:6}  {key}");
                }
                eprintln!(
                    "[coreml-plan] est. cost share: cpu {:.3} gpu {:.3} ane {:.3}",
                    cost[0], cost[1], cost[2]
                );
            }
            Some(counts)
        })
    }
}

/// `arr`'s elements (row-major, as many as `out` holds) into `out`. CoreML
/// and the ANE often pad the inner dimension for alignment, so the backing
/// buffer is read flat only when dense.
fn copy_out(arr: &MLMultiArray, out: &mut [f32]) {
    // SAFETY: plain getters; the buffer is read within `count` elements of
    // its type, and only when its strides make it dense.
    unsafe {
        let have = arr.count().max(0) as usize;
        let n = out.len().min(have);
        let shape = arr.shape();
        let strides = arr.strides();
        let mut expected = 1isize;
        let mut dense = true;
        for i in (0..shape.count()).rev() {
            if strides.objectAtIndex(i).integerValue() != expected {
                dense = false;
                break;
            }
            expected *= shape.objectAtIndex(i).integerValue();
        }
        #[allow(deprecated)]
        let src = arr.dataPointer().as_ptr();
        match arr.dataType() {
            MLMultiArrayDataType::Float32 if dense => {
                std::ptr::copy_nonoverlapping(src.cast::<f32>(), out.as_mut_ptr(), n);
            }
            MLMultiArrayDataType::Float16 if dense => {
                let src = std::slice::from_raw_parts(src.cast::<u16>(), n);
                for (d, &h) in out.iter_mut().zip(src) {
                    *d = half::f16::from_bits(h).to_f32();
                }
            }
            // Strided / other backing: index logically (row-major) so the
            // inner-dim padding is skipped.
            _ => {
                for (k, d) in out.iter_mut().take(n).enumerate() {
                    *d = arr.objectAtIndexedSubscript(k as isize).floatValue();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::op::Activation;
    use rlx_ir::{DType, Graph, Shape};

    /// A relu over `[2, 3]`, packaged at `dir`: its input and output names.
    fn relu_package(dir: &Path) -> (CString, CString) {
        let mut g = Graph::new("ffi_cache_test");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        let y = g.activation(Activation::Relu, x, Shape::new(&[2, 3], DType::F32));
        g.set_outputs(vec![y]);
        let lowered = crate::lower_graph(&g, &Default::default(), &Default::default()).unwrap();
        let bytes = crate::mlpackage::encode_model(&lowered.model).unwrap();
        crate::mlpackage::write_mlpackage_bytes(&bytes, &lowered.blob, dir).unwrap();
        (
            CString::new(lowered.inputs[0].feature_name.clone()).unwrap(),
            CString::new(lowered.outputs[0].feature_name.clone()).unwrap(),
        )
    }

    fn relu(model: &mut CoremlModel, names: &(CString, CString)) -> Vec<f32> {
        let x = [-1.0f32, 2.0, -3.0, 4.0, 0.5, -0.5];
        let mut y = vec![0f32; 6];
        model
            .predict(
                &[(names.0.clone(), vec![2, 3], bytemuck::cast_slice(&x), 0)],
                &mut [(names.1.clone(), &mut y)],
            )
            .unwrap();
        y
    }

    /// A cached .mlmodelc that no longer loads is dropped and the package
    /// compiled again (never a load that fails for good).
    #[test]
    fn a_broken_cache_entry_is_compiled_again() {
        let dir = std::env::temp_dir().join(format!("rlx-coreml-ffi-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pkg = dir.join("relu.mlpackage");
        let cache = dir.join("cache").join("relu.mlmodelc");
        let names = relu_package(&pkg);
        let want = [0.0f32, 2.0, 0.0, 4.0, 0.5, 0.0];

        let mut m = CoremlModel::load(&pkg, 1, Some(&cache)).unwrap();
        assert_eq!(relu(&mut m, &names), want);
        assert!(cache.is_dir(), "the compiled model is kept");
        // (from the cache, now)
        let mut m = CoremlModel::load(&pkg, 1, Some(&cache)).unwrap();
        assert_eq!(relu(&mut m, &names), want);

        // Every file of the cached model garbage.
        for e in walk(&cache) {
            std::fs::write(e, b"not a model").unwrap();
        }
        let mut m = CoremlModel::load(&pkg, 1, Some(&cache)).unwrap();
        assert_eq!(relu(&mut m, &names), want);
        assert!(m.compute_plan().is_some_and(|c| c.iter().sum::<i32>() > 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
        let mut out = vec![];
        for e in std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk(&p))
            } else {
                out.push(p)
            }
        }
        out
    }
}
