//! An ONNX model as its graph's parts (nodes, initializers, inputs, outputs,
//! value infos) over the raw protobuf, so edits are list operations and the
//! rest is written back unchanged.

use crate::model::*;
use crate::pb::Msg;
use std::collections::HashSet;

pub const MODEL_GRAPH: u32 = 7;
pub const MODEL_METADATA: u32 = 14;

pub struct Model {
    pub model: Msg,
    pub graph: Graph,
}

#[derive(Default)]
pub struct Graph {
    pub nodes: Vec<Msg>,
    pub inits: Vec<Msg>,
    pub inputs: Vec<Msg>,
    pub outputs: Vec<Msg>,
    pub value_info: Vec<Msg>,
    /// Every other graph field (name, doc string, ...).
    pub rest: Msg,
}

impl Graph {
    pub fn parse(m: &Msg) -> Result<Graph, String> {
        let mut g = Graph::default();
        for f in &m.fields {
            let list = match f.num {
                G_NODE => &mut g.nodes,
                G_INITIALIZER => &mut g.inits,
                G_INPUT => &mut g.inputs,
                G_OUTPUT => &mut g.outputs,
                G_VALUE_INFO => &mut g.value_info,
                _ => {
                    g.rest.fields.push(f.clone());
                    continue;
                }
            };
            let crate::pb::Value::Bytes(b) = &f.value else {
                return Err(format!("graph field {} is not a message", f.num));
            };
            list.push(Msg::parse(b)?);
        }
        Ok(g)
    }

    pub fn to_msg(&self) -> Msg {
        let mut m = self.rest.clone();
        for (num, list) in [
            (G_NODE, &self.nodes),
            (G_INITIALIZER, &self.inits),
            (G_INPUT, &self.inputs),
            (G_OUTPUT, &self.outputs),
            (G_VALUE_INFO, &self.value_info),
        ] {
            m.fields.extend(list.iter().map(|x| field_bytes(num, x)));
        }
        m
    }

    pub fn init(&self, name: &str) -> Option<Tensor> {
        self.inits
            .iter()
            .find(|t| t.string(T_NAME) == name)
            .map(Tensor::parse)
    }

    pub fn set_init(&mut self, t: &Tensor) {
        match self.inits.iter_mut().find(|m| m.string(T_NAME) == t.name) {
            Some(m) => *m = t.to_msg(),
            None => self.inits.push(t.to_msg()),
        }
    }

    /// Drops initializers no node reads.
    pub fn drop_unused_inits(&mut self) {
        let used: HashSet<String> = self.nodes.iter().flat_map(|n| n.strings(N_INPUT)).collect();
        self.inits.retain(|t| used.contains(&t.string(T_NAME)));
    }

    /// Renames tensor `from` to `to` in every node.
    pub fn rename(&mut self, from: &str, to: &str) {
        for n in &mut self.nodes {
            rename_in_node(n, from, to);
        }
    }

    pub fn index_of_op(&self, op: &str) -> Option<usize> {
        self.nodes.iter().position(|n| Node(n).op() == op)
    }
}

impl Model {
    pub fn load(path: &str) -> Result<Model, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let model = Msg::parse(&bytes).map_err(|e| format!("{path}: {e}"))?;
        let graph = Graph::parse(&model.msg(MODEL_GRAPH)?)?;
        Ok(Model { model, graph })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut m = self.model.clone();
        m.set_msg(MODEL_GRAPH, &self.graph.to_msg());
        m.to_bytes()
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, self.to_bytes()).map_err(|e| format!("{path}: {e}"))
    }

    /// The default-domain opset version.
    pub fn opset(&self) -> i64 {
        self.model
            .msgs(8)
            .unwrap_or_default()
            .iter()
            .find(|o| o.string(1).is_empty())
            .and_then(|o| varint(o, 2))
            .unwrap_or(0) as i64
    }

    /// Sets a metadata entry (adding it at the end if new).
    pub fn set_metadata(&mut self, key: &str, value: &str) {
        let mut entries = self.model.msgs(MODEL_METADATA).unwrap_or_default();
        match entries.iter_mut().find(|e| e.string(1) == key) {
            Some(e) => set_string(e, 2, value),
            None => {
                let mut e = Msg::default();
                e.push_bytes(1, key.as_bytes().to_vec());
                e.push_bytes(2, value.as_bytes().to_vec());
                entries.push(e);
            }
        }
        self.model.set_repeated(MODEL_METADATA, &entries);
    }
}

/// Keeps only the named graph outputs and the nodes and initializers they
/// need; returns the number of nodes kept.
pub fn prune_outputs(g: &mut Graph, keep: &[String]) -> Result<usize, String> {
    let keep: HashSet<&str> = keep.iter().map(String::as_str).collect();
    let outputs: HashSet<String> = g.outputs.iter().map(|o| o.string(V_NAME)).collect();
    let mut missing: Vec<&&str> = keep.iter().filter(|k| !outputs.contains(**k)).collect();
    if !missing.is_empty() {
        missing.sort();
        return Err(format!("no such outputs: {missing:?}"));
    }
    g.outputs
        .retain(|o| keep.contains(o.string(V_NAME).as_str()));
    let mut needed: HashSet<String> = keep.iter().map(|s| s.to_string()).collect();
    let mut wanted = vec![false; g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate().rev() {
        if node.strings(N_OUTPUT).iter().any(|o| needed.contains(o)) {
            wanted[i] = true;
            needed.extend(node.strings(N_INPUT).into_iter().filter(|s| !s.is_empty()));
        }
    }
    let mut i = 0;
    g.nodes.retain(|_| {
        i += 1;
        wanted[i - 1]
    });
    g.inits.retain(|t| needed.contains(&t.string(T_NAME)));
    Ok(g.nodes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prunes_what_the_kept_outputs_do_not_need() {
        let mut g = Graph::default();
        g.nodes
            .push(node("Relu", &["x", "w1"], &["a"], None, vec![]));
        g.nodes
            .push(node("Add", &["a", "w2"], &["keep"], None, vec![]));
        g.nodes
            .push(node("Add", &["a", "w3"], &["drop"], None, vec![]));
        for w in ["w1", "w2", "w3"] {
            g.inits.push(Tensor::from_f32(w, &[1], &[0.0]).to_msg());
        }
        g.outputs.push(value_info("keep", FLOAT, None));
        g.outputs.push(value_info("drop", FLOAT, None));
        assert_eq!(prune_outputs(&mut g, &["keep".into()]).unwrap(), 2);
        let inits: Vec<String> = g.inits.iter().map(|t| t.string(T_NAME)).collect();
        assert_eq!(inits, ["w1", "w2"]);
        assert_eq!(g.outputs.len(), 1);
        assert!(prune_outputs(&mut g, &["nope".into()]).is_err());
    }
}
