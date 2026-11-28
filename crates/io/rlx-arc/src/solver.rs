// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Entries' programs run from an `.rlxp` package: an entry's `program`
//! names one of the package's entries (a `program` entry answering
//! `"solve"`), opened on first use and kept open.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_runtime::model::{Model, open_source};
use serde_json::{Value, json};

use crate::{Entry, Solver};

/// Solves each entry with its program from one package.
pub struct PackageSolver {
    source: String,
    options: Value,
    opened: HashMap<String, Box<dyn Model>>,
}

impl std::fmt::Debug for PackageSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackageSolver")
            .field("source", &self.source)
            .field("opened", &self.opened.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl PackageSolver {
    /// The package at `source`, its entries opened with `options`
    /// (`{device, …}`; `null` for none).
    pub fn new(source: impl Into<String>, options: Value) -> Result<Self> {
        let options = if options.is_null() {
            json!({})
        } else {
            options
        };
        ensure!(options.is_object(), "package options are a JSON object");
        Ok(Self {
            source: source.into(),
            options,
            opened: HashMap::new(),
        })
    }

    /// The package entry `name`, opened.
    pub fn program(&mut self, name: &str) -> Result<&mut Box<dyn Model>> {
        if !self.opened.contains_key(name) {
            let mut options = self.options.clone();
            options["entry"] = json!(name);
            let model = open_source(&self.source, options)
                .with_context(|| format!("opening program `{name}` of {}", self.source))?;
            self.opened.insert(name.to_string(), model);
        }
        Ok(self.opened.get_mut(name).expect("just opened"))
    }
}

impl Solver for PackageSolver {
    fn solve(&mut self, entry: &Entry, params: &Value) -> Result<Value> {
        self.program(&entry.program)?.solve(params, &json!({}))
    }
}

#[cfg(all(test, feature = "program"))]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use rlx_ir::{DType, Graph, GraphExt, Shape};
    use rlx_runtime::model::rlxp;

    use super::*;
    use crate::testing::{BagOfWords, answering, entries};
    use crate::verify::{Policy, Suite, verify};
    use crate::{CacheRouter, Routed, RouterConfig};

    /// The test guest (`tests/guest`), built for wasm32.
    fn guest() -> Vec<u8> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let target = root.join("../../../target/rlx-arc-guest");
        let status = Command::new(env!("CARGO"))
            .args([
                "build",
                "--quiet",
                "--release",
                "--target",
                "wasm32-unknown-unknown",
            ])
            .arg("--manifest-path")
            .arg(root.join("tests/guest/Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target)
            .status()
            .expect("cargo");
        assert!(status.success(), "building the test guest");
        std::fs::read(target.join("wasm32-unknown-unknown/release/rlx_arc_test_guest.wasm"))
            .unwrap()
    }

    /// `scale(x, k) = x·k`.
    fn scale() -> Graph {
        let mut g = Graph::new("scale");
        let x = g.input("x", Shape::new(&[1], DType::F32));
        let k = g.input("k", Shape::new(&[1], DType::F32));
        let y = g.mul(x, k);
        g.set_outputs(vec![y]);
        g
    }

    /// A package with the two entries' programs, one module between them.
    fn package(dir: &Path) -> PathBuf {
        let program = |name: &str| {
            json!({
                "kind": "program",
                "module": "sidecar:arc.wasm",
                "tasks": ["solve"],
                "task": "program",
                "config": {"program": name},
            })
        };
        let mut m = rlx_ir::rlxmodel::Module::new(vec![scale()]);
        m.model = Some(json!({
            "name": "arc-programs", "family": "arc",
            "entries": {
                "convert_length": program("convert_length"),
                "sample_size": program("sample_size"),
            },
        }));
        let path = dir.join("arc.rlxp");
        rlxp::save_package_module(&path, &m, &[], &[("arc.wasm", "application/wasm", guest())])
            .unwrap();
        path
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rlx-arc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn entries_are_solved_by_their_package_programs() {
        let dir = scratch("solve");
        let path = package(&dir);
        let mut solver =
            PackageSolver::new(path.to_str().unwrap(), json!({"device": "cpu"})).unwrap();
        let [units, power] = <[Entry; 2]>::try_from(entries()).unwrap();

        // Through the package's `scale` graph: 5 mi = 8.04672 km.
        let a = solver
            .solve(&units, &json!({"value": 5, "from": "mi", "to": "km"}))
            .unwrap();
        assert_eq!(a["unit"], "km");
        assert!((a["value"].as_f64().unwrap() - 8.04672).abs() < 1e-4, "{a}");
        // In the module: 16 / 0.5² = 64.
        let a = solver
            .solve(&power, &json!({"d": 0.5, "power": 0.8}))
            .unwrap();
        assert_eq!(a, json!({"n": 64.0}));
        assert_eq!(solver.opened.len(), 2);

        // The program's own refusal, and a program the package lacks.
        let e = solver
            .solve(&power, &json!({"d": 0.0, "power": 0.8}))
            .unwrap_err();
        assert!(
            format!("{e:#}").contains("effect size must be positive"),
            "{e:#}"
        );
        let mut missing = units.clone();
        missing.program = "no_such".into();
        let e = solver.solve(&missing, &json!({})).unwrap_err();
        assert!(format!("{e:#}").contains("no entry 'no_such'"), "{e:#}");

        // The package opened whole hands `solve` to the first entry that
        // answers it (by name, `convert_length`); naming the entry is what
        // picks one, as the solver does.
        let mut whole = open_source(path.to_str().unwrap(), json!({"device": "cpu"})).unwrap();
        let a = whole
            .solve(&json!({"value": 1, "from": "km", "to": "m"}), &json!({}))
            .unwrap();
        assert_eq!(a, json!({"value": 1000.0, "unit": "m"}));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The whole path on a real package: route a query, extract, solve in
    /// wasm; and the harness accepts the entry with its program.
    #[test]
    fn a_routed_query_runs_its_package_program_and_verifies() {
        let dir = scratch("route");
        let path = package(&dir);
        let mut solver =
            PackageSolver::new(path.to_str().unwrap(), json!({"device": "cpu"})).unwrap();
        let mut router = CacheRouter::new(RouterConfig {
            min_score: 0.5,
            candidates: 1,
            extract_options: json!({"max_tokens": 48}),
            ..RouterConfig::default()
        });
        for e in entries() {
            router.add(e, &mut BagOfWords).unwrap();
        }
        const Q1: &str = "convert 12 mi to km";
        const Q2: &str = "convert 3 km to m";
        let table = [
            ("convert", Q1, r#"{"value": 12, "from": "mi", "to": "km"}"#),
            ("convert", Q2, r#"{"value": 3, "from": "km", "to": "m"}"#),
        ];
        let got = router
            .route(Q1, &mut BagOfWords, answering(&table).as_mut(), &mut solver)
            .unwrap();
        let Routed::Hit { answer, .. } = got else {
            panic!("{got:?}");
        };
        assert!(
            (answer["value"].as_f64().unwrap() - 19.312128).abs() < 1e-3,
            "{answer}"
        );

        let suite: Suite = serde_json::from_value(json!({
            "entry": "units.length",
            "cases": [
                {"query": Q1, "params": {"value": 12, "from": "mi", "to": "km"},
                 "answer": {"value": 19.312128, "unit": "km"}},
                {"query": Q2, "kind": "parametric", "params": {"value": 3, "from": "km", "to": "m"},
                 "answer": {"value": 3000, "unit": "m"}}
            ],
            "outside": ["how many participants for effect size 0.5 at power 0.8"]
        }))
        .unwrap();
        let policy = Policy {
            tolerance: crate::Tolerance {
                abs: 0.0,
                rel: 1e-5,
            },
            ..Policy::default()
        };
        let rep = verify(
            &router,
            &suite,
            &mut BagOfWords,
            answering(&table).as_mut(),
            &mut solver,
            &policy,
        )
        .unwrap();
        assert!(rep.accepted, "{:?}", rep.reasons);
        assert_eq!(rep.rates.program.value(), Some(1.0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
