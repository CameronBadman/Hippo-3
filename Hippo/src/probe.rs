pub struct Probe {
    pub id: usize,
    pub vector: Vec<f32>,
    pub witnesses: Vec<usize>,
}

impl Probe {
    pub fn new(id: usize, vector: Vec<f32>) -> Self {
        Self {
            id,
            vector,
            witnesses: Vec::new(),
        }
    }

    pub fn add_witness(&mut self, point_id: usize) {
        self.witnesses.push(point_id);
    }
}
