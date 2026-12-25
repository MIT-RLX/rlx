import { highlight, version } from '#lib/server/repo.ts';
import type { PageServerLoad } from './$types';

const quickstart = `
use rlx::prelude::*;

let mut g = Graph::new("hello");
let x = g.input("x", Shape::new(&[1, 4], DType::F32));
let w = g.param("w", Shape::new(&[4, 2], DType::F32));
let y = g.mm(x, w); // GraphExt builders infer the output shape
let y = g.relu(y);
g.set_outputs(vec![y]);

let mut compiled = Session::new(Device::Cpu).compile(g);
compiled.set_param("w", &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
let out = compiled.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
assert_eq!(out[0], vec![4.0, 6.0]);
`;

const dsl = `
use rlx::prelude::*; // feature \`tensor\`

let g = rlx! {
    graph "mlp";
    input x: [?, 784];              // \`?\` = dynamic batch
    param w1: [784, 256];  param b1: [256];
    param w2: [256, 10];   param b2: [10];

    let h = gelu(x @ w1 + b1);
    let y = h @ w2 + b2;
    out y;                          // → rlx_ir::Graph
};
`;

const install = `
[dependencies]
rlx = { version = "0.2", features = ["cpu"] }            # CPU
# rlx = { version = "0.2", features = ["cpu", "metal"] } # + Apple GPU
`;


export const load: PageServerLoad = () => ({
	version,
	code: {
		quickstart: highlight(quickstart, 'rust'),
		dsl: highlight(dsl, 'rust'),
		install: highlight(install, 'ini')
	}
});
