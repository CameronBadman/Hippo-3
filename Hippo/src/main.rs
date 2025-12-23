use hippocampus::WitnessComplex;
use instant_distance::{Builder, Search};
use rand::Rng;
use std::time::Instant;

const DIMENSIONS: usize = 512;
const K_WITNESSES: usize = 5;
const SEARCH_K: usize = 10;

#[derive(Clone)]
struct Vector(Vec<f32>);

impl instant_distance::Point for Vector {
    fn distance(&self, other: &Self) -> f32 {
        self.0
            .iter()
            .zip(other.0.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt()
    }
}

fn generate_random_vector(rng: &mut impl Rng, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| rng.gen::<f32>()).collect()
}

fn generate_clustered_vector(rng: &mut impl Rng, centroid: &[f32], std_dev: f32) -> Vec<f32> {
    centroid
        .iter()
        .map(|&c| c + rng.gen_range(-std_dev..std_dev))
        .collect()
}

fn main() {
    println!("=== HIPPOCAMPUS vs HNSW - SCALE BENCHMARK ===\n");
    
    run_scale_test(10_000, 1_000, 100, 200);
    run_scale_test(100_000, 5_000, 200, 500);
    run_scale_test(1_000_000, 10_000, 500, 1000);
}

fn run_scale_test(num_points: usize, num_probes: usize, num_clusters: usize, num_nearby_probes: usize) {
    println!("=== {} POINTS ===\n", num_points);
    
    let mut rng = rand::thread_rng();
    
    println!("Generating {} clusters...", num_clusters);
    let centroids: Vec<Vec<f32>> = (0..num_clusters)
        .map(|_| generate_random_vector(&mut rng, DIMENSIONS))
        .collect();

    println!("Generating {} points...", num_points);
    let gen_start = Instant::now();
    let points: Vec<Vec<f32>> = (0..num_points)
        .map(|i| {
            let centroid = &centroids[i % num_clusters];
            generate_clustered_vector(&mut rng, centroid, 0.1)
        })
        .collect();
    println!("Generated in {:.2?}\n", gen_start.elapsed());
    
    let queries: Vec<Vec<f32>> = (0..100)
        .map(|i| {
            let centroid = &centroids[i % num_clusters];
            generate_clustered_vector(&mut rng, centroid, 0.1)
        })
        .collect();

    run_hippocampus_test(&points, &queries, &centroids, num_probes, num_nearby_probes);
    println!();
    
    if num_points <= 100_000 {
        run_hnsw_test(&points, &queries);
    } else {
        println!("HNSW: Skipped (too slow for {}+ points in this env)\n", num_points);
    }
    
    println!();
}

fn run_hippocampus_test(
    points: &[Vec<f32>], 
    queries: &[Vec<f32>], 
    centroids: &[Vec<f32>],
    num_probes: usize,
    num_nearby_probes: usize
) {
    println!("HIPPOCAMPUS ({} probes, {} nearby):", num_probes, num_nearby_probes);
    
    let mut index = WitnessComplex::new(DIMENSIONS, K_WITNESSES, num_probes, num_nearby_probes);

    let mut rng = rand::thread_rng();
    let sample_vectors: Vec<Vec<f32>> = (0..num_probes)
        .map(|i| generate_clustered_vector(&mut rng, &centroids[i % centroids.len()], 0.1))
        .collect();
    
    let probe_start = Instant::now();
    index.sample_probes(&sample_vectors);
    let probe_time = probe_start.elapsed();

    let insert_start = Instant::now();
    for point in points {
        index.insert(point.clone());
    }
    let insert_time = insert_start.elapsed();
    let avg_insert = insert_time.as_secs_f64() * 1000.0 / points.len() as f64;

    let search_start = Instant::now();
    let mut total_checked = 0usize;
    let mut total_pruned = 0usize;
    
    for query in queries {
        let (_, checked, _, pruned) = index.search_with_stats(query, SEARCH_K);
        total_checked += checked;
        total_pruned += pruned;
    }
    let search_time = search_start.elapsed();
    let avg_search = search_time.as_secs_f64() * 1000.0 / queries.len() as f64;
    let avg_checked = total_checked / queries.len();
    let prune_pct = 100.0 * total_pruned as f64 / (queries.len() * points.len()) as f64;

    let mut recall_sum = 0.0;
    for query in queries.iter().take(10) {
        let results = index.search(query, SEARCH_K);
        let brute = index.brute_force_search(query, SEARCH_K);
        let result_ids: std::collections::HashSet<usize> = results.iter().map(|(id, _)| *id).collect();
        let bf_ids: std::collections::HashSet<usize> = brute.iter().map(|(id, _)| *id).collect();
        recall_sum += result_ids.intersection(&bf_ids).count() as f64 / SEARCH_K as f64;
    }
    let recall = recall_sum / 10.0 * 100.0;

    println!("  Probe sampling: {:.2?}", probe_time);
    println!("  Insert total: {:.2?} ({:.3}ms avg)", insert_time, avg_insert);
    println!("  Search: {:.3}ms avg", avg_search);
    println!("  Points checked: {} avg ({:.1}% pruned)", avg_checked, prune_pct);
    println!("  Recall: {:.1}%", recall);
}

fn run_hnsw_test(points: &[Vec<f32>], queries: &[Vec<f32>]) {
    println!("HNSW (instant-distance):");
    
    let hnsw_points: Vec<Vector> = points.iter().map(|p| Vector(p.clone())).collect();
    let values: Vec<usize> = (0..points.len()).collect();
    
    let build_start = Instant::now();
    let hnsw = Builder::default().build(hnsw_points, values);
    let build_time = build_start.elapsed();
    let avg_insert = build_time.as_secs_f64() * 1000.0 / points.len() as f64;

    let search_start = Instant::now();
    let mut search = Search::default();
    for query in queries {
        let q = Vector(query.clone());
        for _ in hnsw.search(&q, &mut search).take(SEARCH_K) {}
    }
    let search_time = search_start.elapsed();
    let avg_search = search_time.as_secs_f64() * 1000.0 / queries.len() as f64;

    let mut recall_sum = 0.0;
    for query in queries.iter().take(10) {
        let q = Vector(query.clone());
        let mut search = Search::default();
        let hnsw_results: Vec<usize> = hnsw
            .search(&q, &mut search)
            .take(SEARCH_K)
            .map(|item| *item.value)
            .collect();
        
        let mut brute_dists: Vec<(usize, f32)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let d: f32 = p.iter().zip(query.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
                (i, d)
            })
            .collect();
        brute_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let bf_ids: std::collections::HashSet<usize> = brute_dists.iter().take(SEARCH_K).map(|(id, _)| *id).collect();
        let hnsw_ids: std::collections::HashSet<usize> = hnsw_results.into_iter().collect();
        
        recall_sum += hnsw_ids.intersection(&bf_ids).count() as f64 / SEARCH_K as f64;
    }
    let recall = recall_sum / 10.0 * 100.0;

    println!("  Build time: {:.2?} ({:.3}ms avg)", build_time, avg_insert);
    println!("  Search: {:.3}ms avg", avg_search);
    println!("  Recall: {:.1}%", recall);
}
