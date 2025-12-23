pub struct Point {
    pub id: usize,
    pub vector: Vec<f32>,
    pub witness_probes: Vec<usize>,
    pub witness_distances: Vec<f32>,
}

impl Point {
    pub fn new(
        id: usize,
        vector: Vec<f32>,
        witness_probes: Vec<usize>,
        witness_distances: Vec<f32>,
    ) -> Self {
        Self {
            id,
            vector,
            witness_probes,
            witness_distances,
        }
    }
}
