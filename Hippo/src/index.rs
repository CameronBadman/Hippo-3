use std::collections::BinaryHeap;
use std::cmp::Ordering;

use crate::probe::Probe;
use crate::point::Point;

#[derive(Clone, Copy)]
struct DistanceEntry {
    id: usize,
    distance: f32,
}

impl PartialEq for DistanceEntry {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for DistanceEntry {}

impl PartialOrd for DistanceEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DistanceEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.partial_cmp(&other.distance).unwrap_or(Ordering::Equal)
    }
}

pub struct WitnessComplex {
    pub dimensions: usize,
    pub k_witnesses: usize,
    pub num_nearby_probes: usize,
    pub probes: Vec<Probe>,
    probe_vectors: Vec<f32>,
    points: Vec<Point>,
    point_vectors: Vec<f32>,
}

impl WitnessComplex {
    pub fn new(
        dimensions: usize,
        k_witnesses: usize,
        num_probes: usize,
        num_nearby_probes: usize,
    ) -> Self {
        Self {
            dimensions,
            k_witnesses,
            num_nearby_probes,
            probes: Vec::with_capacity(num_probes),
            probe_vectors: Vec::with_capacity(num_probes * dimensions),
            points: Vec::new(),
            point_vectors: Vec::new(),
        }
    }
    
    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn sample_probes(&mut self, sample_vectors: &[Vec<f32>]) {
        if sample_vectors.is_empty() {
            return;
        }

        let num_probes = self.probes.capacity();
        let n = sample_vectors.len();
        
        let mut selected_indices: Vec<usize> = Vec::with_capacity(num_probes);
        let mut min_distances: Vec<f32> = vec![f32::MAX; n];

        selected_indices.push(0);
        
        for i in 0..n {
            min_distances[i] = euclidean_distance_fast(&sample_vectors[0], &sample_vectors[i]);
        }

        while selected_indices.len() < num_probes && selected_indices.len() < n {
            let mut farthest_idx = 0;
            let mut farthest_dist = 0.0f32;
            
            for i in 0..n {
                if min_distances[i] > farthest_dist {
                    farthest_dist = min_distances[i];
                    farthest_idx = i;
                }
            }

            selected_indices.push(farthest_idx);
            min_distances[farthest_idx] = 0.0;

            for i in 0..n {
                if min_distances[i] > 0.0 {
                    let d = euclidean_distance_fast(&sample_vectors[farthest_idx], &sample_vectors[i]);
                    if d < min_distances[i] {
                        min_distances[i] = d;
                    }
                }
            }
        }

        for (probe_id, &vec_idx) in selected_indices.iter().enumerate() {
            self.probes.push(Probe::new(probe_id, sample_vectors[vec_idx].clone()));
            self.probe_vectors.extend_from_slice(&sample_vectors[vec_idx]);
        }
    }

    #[inline(always)]
    fn compute_all_probe_distances(&self, vector: &[f32]) -> Vec<f32> {
        let num_probes = self.probes.len();
        let dims = self.dimensions;
        let mut distances = vec![0.0f32; num_probes];
        
        for p in 0..num_probes {
            let offset = p * dims;
            distances[p] = euclidean_distance_slice(vector, &self.probe_vectors[offset..offset+dims]);
        }
        distances
    }

    #[inline(always)]
    fn find_k_nearest_probes(&self, probe_distances: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let k = self.k_witnesses;
        let mut heap: BinaryHeap<(OrderedFloat, usize)> = BinaryHeap::with_capacity(k + 1);
        
        for (i, &dist) in probe_distances.iter().enumerate() {
            if heap.len() < k {
                heap.push((OrderedFloat(dist), i));
            } else if dist < heap.peek().unwrap().0.0 {
                heap.pop();
                heap.push((OrderedFloat(dist), i));
            }
        }
        
        let mut results: Vec<(usize, f32)> = heap.into_iter().map(|(d, i)| (i, d.0)).collect();
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        let ids: Vec<usize> = results.iter().map(|(i, _)| *i).collect();
        let dists: Vec<f32> = results.iter().map(|(_, d)| *d).collect();
        (ids, dists)
    }

    pub fn insert(&mut self, vector: Vec<f32>) -> usize {
        let id = self.points.len();

        let probe_distances = self.compute_all_probe_distances(&vector);
        let (witness_probes, witness_distances) = self.find_k_nearest_probes(&probe_distances);

        for &probe_id in &witness_probes {
            self.probes[probe_id].add_witness(id);
        }

        self.point_vectors.extend_from_slice(&vector);
        let point = Point::new(id, vec![], witness_probes, witness_distances);
        self.points.push(point);

        id
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let probe_distances = self.compute_all_probe_distances(query);
        let dims = self.dimensions;

        let mut lower_bounds: Vec<(usize, f32)> = Vec::with_capacity(self.points.len());
        for (point_id, point) in self.points.iter().enumerate() {
            let mut min_lb = f32::MAX;
            for (i, &wp_id) in point.witness_probes.iter().enumerate() {
                let lb = (probe_distances[wp_id] - point.witness_distances[i]).abs();
                if lb < min_lb {
                    min_lb = lb;
                }
            }
            lower_bounds.push((point_id, min_lb));
        }
        
        lower_bounds.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut candidates: BinaryHeap<DistanceEntry> = BinaryHeap::new();
        let mut current_best = f32::MAX;

        for (point_id, lower_bound) in lower_bounds {
            if lower_bound > current_best {
                break;
            }

            let offset = point_id * dims;
            let actual_distance = euclidean_distance_slice(query, &self.point_vectors[offset..offset+dims]);
            
            if candidates.len() < k {
                candidates.push(DistanceEntry { id: point_id, distance: actual_distance });
                if candidates.len() == k {
                    current_best = candidates.peek().unwrap().distance;
                }
            } else if actual_distance < current_best {
                candidates.pop();
                candidates.push(DistanceEntry { id: point_id, distance: actual_distance });
                current_best = candidates.peek().unwrap().distance;
            }
        }

        let mut results: Vec<(usize, f32)> = candidates
            .into_iter()
            .map(|e| (e.id, e.distance))
            .collect();
        results.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        results
    }

    pub fn search_with_stats(&self, query: &[f32], k: usize) -> (Vec<(usize, f32)>, usize, usize, usize) {
        let probe_distances = self.compute_all_probe_distances(query);
        let dims = self.dimensions;

        let mut lower_bounds: Vec<(usize, f32)> = Vec::with_capacity(self.points.len());
        for (point_id, point) in self.points.iter().enumerate() {
            let mut min_lb = f32::MAX;
            for (i, &wp_id) in point.witness_probes.iter().enumerate() {
                let lb = (probe_distances[wp_id] - point.witness_distances[i]).abs();
                if lb < min_lb {
                    min_lb = lb;
                }
            }
            lower_bounds.push((point_id, min_lb));
        }
        
        lower_bounds.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut candidates: BinaryHeap<DistanceEntry> = BinaryHeap::new();
        let mut current_best = f32::MAX;
        let mut distance_computations = self.probes.len();
        let mut points_checked = 0usize;
        let mut points_pruned = 0usize;

        for (point_id, lower_bound) in lower_bounds {
            if lower_bound > current_best {
                points_pruned += 1;
                continue;
            }

            points_checked += 1;
            distance_computations += 1;
            let offset = point_id * dims;
            let actual_distance = euclidean_distance_slice(query, &self.point_vectors[offset..offset+dims]);
            
            if candidates.len() < k {
                candidates.push(DistanceEntry { id: point_id, distance: actual_distance });
                if candidates.len() == k {
                    current_best = candidates.peek().unwrap().distance;
                }
            } else if actual_distance < current_best {
                candidates.pop();
                candidates.push(DistanceEntry { id: point_id, distance: actual_distance });
                current_best = candidates.peek().unwrap().distance;
            }
        }

        let mut results: Vec<(usize, f32)> = candidates
            .into_iter()
            .map(|e| (e.id, e.distance))
            .collect();
        results.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        (results, points_checked, distance_computations, points_pruned)
    }

    pub fn brute_force_search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let dims = self.dimensions;
        let mut distances: Vec<(usize, f32)> = (0..self.points.len())
            .map(|id| {
                let offset = id * dims;
                (id, euclidean_distance_slice(query, &self.point_vectors[offset..offset+dims]))
            })
            .collect();
        
        distances.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        distances.truncate(k);
        distances
    }
}

#[derive(Clone, Copy, PartialEq)]
struct OrderedFloat(f32);

impl Eq for OrderedFloat {}

impl PartialOrd for OrderedFloat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedFloat {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

#[inline(always)]
fn euclidean_distance_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let len = a.len();
    let mut i = 0;
    
    while i + 8 <= len {
        unsafe {
            let d0 = *a.get_unchecked(i) - *b.get_unchecked(i);
            let d1 = *a.get_unchecked(i+1) - *b.get_unchecked(i+1);
            let d2 = *a.get_unchecked(i+2) - *b.get_unchecked(i+2);
            let d3 = *a.get_unchecked(i+3) - *b.get_unchecked(i+3);
            let d4 = *a.get_unchecked(i+4) - *b.get_unchecked(i+4);
            let d5 = *a.get_unchecked(i+5) - *b.get_unchecked(i+5);
            let d6 = *a.get_unchecked(i+6) - *b.get_unchecked(i+6);
            let d7 = *a.get_unchecked(i+7) - *b.get_unchecked(i+7);
            sum += d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 + d6*d6 + d7*d7;
        }
        i += 8;
    }
    while i < len {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum.sqrt()
}

#[inline(always)]
fn euclidean_distance_fast(a: &[f32], b: &[f32]) -> f32 {
    euclidean_distance_slice(a, b)
}

pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    euclidean_distance_slice(a, b)
}
