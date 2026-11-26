use nalgebra::DMatrix;
use platos_key::{
    Fact, ProcrustesMap, RecallOutcome, compose_maps, pca_project, transfer_accuracy,
};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

fn main() {
    println!("Plato's Key - Rust demo");
    println!("=======================\n");

    let mut rng = StdRng::seed_from_u64(7);
    let n = 2000;
    let latent_dim = 64;
    let donor_dim = 128;
    let recipient_dim = 96;

    let facts: Vec<Fact> = (0..n)
        .map(|i| Fact::new(format!("subject-{i}"), format!("answer-{i}"), "synthetic"))
        .collect();

    // Shared latent keys represent a common underlying structure.
    let latent = random_matrix(latent_dim, n, &mut rng);
    let donor_proj = random_matrix(donor_dim, latent_dim, &mut rng);
    let recipient_proj = random_matrix(recipient_dim, latent_dim, &mut rng);
    let donor_raw = &donor_proj * &latent;
    let recipient_raw = &recipient_proj * &latent;

    let split = (n as f64 * 0.8) as usize;
    let _train_facts = facts[..split].to_vec();
    let test_facts = facts[split..].to_vec();
    let train_donor = donor_raw.columns(0, split).into_owned();
    let train_recipient = recipient_raw.columns(0, split).into_owned();
    let test_donor = donor_raw.columns(split, n - split).into_owned();
    let test_recipient = recipient_raw.columns(split, n - split).into_owned();

    let map = ProcrustesMap::fit(&train_donor, &train_recipient);

    let mut outcomes = Vec::new();
    for i in 0..test_facts.len() {
        let donor_key = test_donor.column(i).into_owned();
        let mapped = map.apply_raw_col(&donor_key);
        let pred = nearest_answer_col(&mapped, &test_recipient, &test_facts);
        let correct = pred == test_facts[i].answer;
        outcomes.push(RecallOutcome {
            fact: test_facts[i].clone(),
            predicted: pred,
            correct,
        });
    }
    let report = transfer_accuracy(&outcomes);
    println!("Synthetic transfer");
    println!("  facts: {}", test_facts.len());
    println!("  transfer accuracy: {:.1}%", report.accuracy * 100.0);

    // Chaining demo: A->B->C should approximate A->C.
    let mid_dim = 112;
    let mid_proj = random_matrix(mid_dim, latent_dim, &mut rng);
    let mid_raw = &mid_proj * &latent;
    let train_mid = mid_raw.columns(0, split).into_owned();
    let ab = ProcrustesMap::fit(&train_donor, &train_mid);
    let bc = ProcrustesMap::fit(&train_mid, &train_recipient);
    let ac = ProcrustesMap::fit(&train_donor, &train_recipient);
    let chained = compose_maps(&ab, &bc);
    let chain_report = eval_map(&chained, &test_donor, &test_recipient, &test_facts);
    let direct_report = eval_map(&ac, &test_donor, &test_recipient, &test_facts);
    let retention = if direct_report.accuracy == 0.0 {
        0.0
    } else {
        chain_report.accuracy / direct_report.accuracy
    };
    println!("\nChaining");
    println!("  direct A->C: {:.1}%", direct_report.accuracy * 100.0);
    println!("  chained A->B->C: {:.1}%", chain_report.accuracy * 100.0);
    println!("  retention: {:.1}%", retention * 100.0);

    // Compression demo.
    let compressed_donor = pca_project(&test_donor, 32);
    let compressed_recipient = pca_project(&test_recipient, 32);
    let comp_report = eval_map(&map, &compressed_donor, &compressed_recipient, &test_facts);
    let comp_retention = if report.accuracy == 0.0 {
        0.0
    } else {
        comp_report.accuracy / report.accuracy
    };
    println!("\nCompression (PCA k=32)");
    println!("  transfer accuracy: {:.1}%", comp_report.accuracy * 100.0);
    println!("  retention vs full: {:.1}%", comp_retention * 100.0);

    println!("\nNote: This is a geometric/synthetic demo of the Plato's Key map.");
    println!("Real use requires extracting LLM hidden states for recalled facts.");
}

fn random_matrix(rows: usize, cols: usize, rng: &mut StdRng) -> DMatrix<f64> {
    let normal = Normal::new(0.0, 1.0).expect("normal");
    DMatrix::from_fn(rows, cols, |_, _| normal.sample(rng))
}

fn nearest_answer_col(
    mapped: &nalgebra::DVector<f64>,
    recipient_keys: &DMatrix<f64>,
    facts: &[Fact],
) -> String {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;
    for (i, col) in recipient_keys.column_iter().enumerate() {
        let diff = col - mapped;
        let dist = diff.norm_squared();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }
    facts[best_idx].answer.clone()
}

fn eval_map(
    map: &ProcrustesMap,
    donor: &DMatrix<f64>,
    recipient: &DMatrix<f64>,
    facts: &[Fact],
) -> platos_key::TransferReport {
    let mut outcomes = Vec::with_capacity(facts.len());
    for i in 0..facts.len() {
        let mapped = map.apply_raw_col(&donor.column(i).into_owned());
        let pred = nearest_answer_col(&mapped, recipient, facts);
        let correct = pred == facts[i].answer;
        outcomes.push(RecallOutcome {
            fact: facts[i].clone(),
            predicted: pred,
            correct,
        });
    }
    transfer_accuracy(&outcomes)
}
