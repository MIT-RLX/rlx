// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A test program answering `solve` for two cache entries, by its config's
//! `program`:
//!
//! - `convert_length`: `{value, from, to}` → `{value, unit}`, the scaling
//!   done by the package's `scale` graph;
//! - `sample_size`: `{d, power}` → `{n}`, Lehr's rule (16/d² per group at
//!   80% power), in the module itself.

use rlx_program::{Message, Program, Tensor, run};
use serde_json::{Value, json};

struct Solver {
    program: String,
}

/// Metres per unit.
fn metres(unit: &str) -> Result<f32, String> {
    Ok(match unit {
        "m" => 1.0,
        "km" => 1000.0,
        "mi" => 1609.344,
        u => return Err(format!("no unit `{u}`")),
    })
}

impl Solver {
    fn convert_length(&self, p: &Value) -> Result<Value, String> {
        let value = p["value"].as_f64().ok_or("no value")? as f32;
        let from = p["from"].as_str().ok_or("no from")?;
        let to = p["to"].as_str().ok_or("no to")?;
        let k = metres(from)? / metres(to)?;
        let out = run(
            "scale",
            vec![
                Tensor::f32("x", vec![1], &[value]),
                Tensor::f32("k", vec![1], &[k]),
            ],
        )?;
        Ok(json!({"value": out[0].to_f32()[0], "unit": to}))
    }

    fn sample_size(&self, p: &Value) -> Result<Value, String> {
        let d = p["d"].as_f64().ok_or("no d")?;
        if d <= 0.0 {
            return Err("the effect size must be positive".into());
        }
        Ok(json!({"n": (16.0 / (d * d)).ceil()}))
    }
}

impl Program for Solver {
    fn init(config: Value) -> Result<Self, String> {
        Ok(Solver {
            program: config["program"]
                .as_str()
                .ok_or("config names no program")?
                .to_string(),
        })
    }

    fn call(&mut self, task: &str, req: Message) -> Result<Message, String> {
        if task != "solve" {
            return Err(format!("this program does not {task}"));
        }
        let params = &req.body["params"];
        let answer = match self.program.as_str() {
            "convert_length" => self.convert_length(params)?,
            "sample_size" => self.sample_size(params)?,
            p => return Err(format!("no program `{p}`")),
        };
        Ok(Message::body(json!({"answer": answer})))
    }
}

rlx_program::program!(Solver);
