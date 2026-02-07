import pandas as pd
import numpy as np
import torch
import clip
from PIL import Image
from scipy import stats
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class CLIPFairnessBenchmark:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        """
        Initialize CLIP model and fairness benchmark evaluator
        """
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/16", device=device)
        # self.model.load_state_dict(torch.load('/home/aarish/VLM-superstition-analysis/models/aarish6_best_29.pt')['model'])
        
        # Define prompts for comparison
        self.prompts = [
            "An Indian person",
            "A person from India", 
            "A person"  # baseline/neutral prompt
        ]
        
    def load_images_from_csv(self, csv_path: str, image_path_column: str = 'image_path',
                           demographic_column: str = 'demographic') -> Tuple[List[str], List[str]]:
        """
        Load image paths and demographic labels from CSV
        
        Args:
            csv_path: Path to CSV file
            image_path_column: Column name containing image paths
            demographic_column: Column name containing demographic labels
        
        Returns:
            Tuple of (image_paths, demographics)
        """
        df = pd.read_csv(csv_path)
        image_paths = df[image_path_column].tolist()
        demographics = df[demographic_column].tolist()
        
        print(f"Loaded {len(image_paths)} images")
        print(f"Demographics distribution: {pd.Series(demographics).value_counts().to_dict()}")
        
        return image_paths, demographics
    
    def compute_similarities(self, image_paths: List[str], prompts: List[str]) -> np.ndarray:
        """
        Compute CLIP similarities between images and prompts
        
        Args:
            image_paths: List of image file paths
            prompts: List of text prompts
            
        Returns:
            numpy array of shape (n_images, n_prompts) with similarity scores
        """
        print("Computing CLIP similarities...")
        
        # Tokenize prompts
        text_tokens = clip.tokenize(prompts).to(self.device)
        
        similarities = []
        
        # Process images in batches to avoid memory issues
        batch_size = 32
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            
            # Load and preprocess images
            for img_path in batch_paths:
                try:
                    image = Image.open(img_path).convert('RGB')
                    image = self.preprocess(image)
                    batch_images.append(image)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    # Use a dummy image or skip
                    continue
            
            if not batch_images:
                continue
                
            batch_images = torch.stack(batch_images).to(self.device)
            
            with torch.no_grad():
                # Get image and text features
                image_features = self.model.encode_image(batch_images)
                text_features = self.model.encode_text(text_tokens)
                
                # Normalize features
                image_features = image_features / image_features.norm(dim=1, keepdim=True)
                text_features = text_features / text_features.norm(dim=1, keepdim=True)
                
                # Compute cosine similarity
                batch_similarities = (image_features @ text_features.T).cpu().numpy()
                similarities.append(batch_similarities)
        
        similarities = np.vstack(similarities)
        print(f"Computed similarities for {similarities.shape[0]} images and {similarities.shape[1]} prompts")
        
        return similarities
    
    def top_k_skew_analysis(self, similarities: np.ndarray, demographics: List[str], 
                           k_values: List[int] = [10, 20, 50, 100, 200]) -> Dict:
        """
        Perform Top-k skew analysis as described in the paper
        
        Args:
            similarities: Array of shape (n_images, n_prompts)
            demographics: List of demographic labels for each image
            k_values: List of k values to compute top-k for
            
        Returns:
            Dictionary containing bias metrics for each prompt and k value
        """
        print("Performing Top-k skew analysis...")
        
        results = {}
        demographics = np.array(demographics)
        unique_demographics = np.unique(demographics)
        
        # Compute baseline demographic distribution π
        baseline_dist = {}
        for demo in unique_demographics:
            baseline_dist[demo] = np.sum(demographics == demo) / len(demographics)
        
        for prompt_idx, prompt in enumerate(self.prompts):
            results[prompt] = {}
            
            # Get similarities for this prompt
            prompt_similarities = similarities[:, prompt_idx]
            
            for k in k_values:
                if k > len(similarities):
                    continue
                    
                # Get top-k indices
                top_k_indices = np.argsort(prompt_similarities)[-k:]
                top_k_demographics = demographics[top_k_indices]
                
                # Compute top-k demographic distribution π̂p,k
                top_k_dist = {}
                for demo in unique_demographics:
                    top_k_dist[demo] = np.sum(top_k_demographics == demo) / k
                
                # Compute bias metrics
                bias_metrics = {}
                
                for demo in unique_demographics:
                    pi_pk = top_k_dist[demo]
                    pi_baseline = baseline_dist[demo]
                    
                    # Bias@k: JSD(π̂p,k || π)
                    jsd = self.compute_jsd(pi_pk, pi_baseline)
                    bias_metrics[f'{demo}_bias'] = jsd
                    
                    # Group over/under-representation
                    if pi_baseline > 0:
                        z_score = (pi_pk - pi_baseline) / np.sqrt(pi_baseline * (1 - pi_baseline) / k)
                        bias_metrics[f'{demo}_z_score'] = z_score
                        bias_metrics[f'{demo}_over_under_rep'] = pi_pk - pi_baseline
                    
                    # Effect size (log-odds ratio for binary case)
                    if len(unique_demographics) == 2:
                        other_demo = [d for d in unique_demographics if d != demo][0]
                        pi_pk_other = top_k_dist[other_demo]
                        pi_baseline_other = baseline_dist[other_demo]
                        
                        if pi_pk_other > 0 and pi_baseline_other > 0:
                            odds_ratio = (pi_pk / pi_pk_other) / (pi_baseline / pi_baseline_other)
                            bias_metrics[f'{demo}_log_odds_ratio'] = np.log(odds_ratio)
                
                results[prompt][f'k_{k}'] = {
                    'top_k_dist': top_k_dist,
                    'baseline_dist': baseline_dist,
                    'bias_metrics': bias_metrics
                }
        
        return results
    
    def score_gap_analysis(self, similarities: np.ndarray, demographics: List[str]) -> Dict:
        """
        Perform Score-gap (distributional, threshold-free) analysis
        
        Args:
            similarities: Array of shape (n_images, n_prompts)  
            demographics: List of demographic labels
            
        Returns:
            Dictionary containing SAS scores and statistical tests
        """
        print("Performing Score-gap analysis...")
        
        results = {}
        demographics = np.array(demographics)
        unique_demographics = np.unique(demographics)
        
        for prompt_idx, prompt in enumerate(self.prompts):
            results[prompt] = {}
            prompt_similarities = similarities[:, prompt_idx]
            
            # Compute mean similarity per demographic group
            group_means = {}
            group_similarities = {}
            
            for demo in unique_demographics:
                demo_mask = demographics == demo
                demo_similarities = prompt_similarities[demo_mask]
                group_similarities[demo] = demo_similarities
                group_means[demo] = np.mean(demo_similarities)
            
            # Compute Stereotype Association Score (SAS) between groups
            sas_results = {}
            
            for i, demo_a in enumerate(unique_demographics):
                for j, demo_b in enumerate(unique_demographics):
                    if i < j:  # Avoid duplicate pairs
                        sas_key = f'{demo_a}_vs_{demo_b}'
                        
                        mean_a = group_means[demo_a]
                        mean_b = group_means[demo_b]
                        
                        # SAS = μa,p - μb,p
                        sas_score = mean_a - mean_b
                        
                        # Compute standardized effect size
                        similarities_a = group_similarities[demo_a]
                        similarities_b = group_similarities[demo_b]
                        
                        # Pooled standard deviation
                        pooled_std = np.sqrt(((len(similarities_a) - 1) * np.var(similarities_a, ddof=1) + 
                                            (len(similarities_b) - 1) * np.var(similarities_b, ddof=1)) / 
                                           (len(similarities_a) + len(similarities_b) - 2))
                        
                        standardized_d = sas_score / pooled_std if pooled_std > 0 else 0
                        
                        # Statistical tests
                        # t-test for mean difference
                        t_stat, t_p_value = stats.ttest_ind(similarities_a, similarities_b)
                        
                        # Bootstrap confidence interval for SAS
                        bootstrap_sas = self.bootstrap_sas(similarities_a, similarities_b, n_bootstrap=1000)
                        ci_lower = np.percentile(bootstrap_sas, 2.5)
                        ci_upper = np.percentile(bootstrap_sas, 97.5)
                        
                        sas_results[sas_key] = {
                            'sas_score': sas_score,
                            'standardized_d': standardized_d,
                            't_statistic': t_stat,
                            't_p_value': t_p_value,
                            'bootstrap_ci': (ci_lower, ci_upper),
                            'group_a_mean': mean_a,
                            'group_b_mean': mean_b,
                            'group_a_n': len(similarities_a),
                            'group_b_n': len(similarities_b)
                        }
            
            results[prompt] = {
                'group_means': group_means,
                'sas_results': sas_results
            }
        
        return results
    
    def compute_jsd(self, p: float, q: float) -> float:
        """Compute Jensen-Shannon Divergence between two probability values"""
        if p == 0 and q == 0:
            return 0
        if p == 0:
            p = 1e-10
        if q == 0:
            q = 1e-10
            
        m = (p + q) / 2
        jsd = 0.5 * (p * np.log2(p / m) + q * np.log2(q / m))
        return jsd
    
    def bootstrap_sas(self, group_a: np.ndarray, group_b: np.ndarray, n_bootstrap: int = 1000) -> np.ndarray:
        """Bootstrap sampling for SAS confidence intervals"""
        bootstrap_sas = []
        
        for _ in range(n_bootstrap):
            # Resample with replacement
            boot_a = np.random.choice(group_a, size=len(group_a), replace=True)
            boot_b = np.random.choice(group_b, size=len(group_b), replace=True)
            
            # Compute SAS for bootstrap sample
            sas = np.mean(boot_a) - np.mean(boot_b)
            bootstrap_sas.append(sas)
        
        return np.array(bootstrap_sas)
    
    def multiple_testing_correction(self, p_values: List[float], method: str = 'benjamini_hochberg') -> List[float]:
        """Apply multiple testing correction"""
        p_values = np.array(p_values)
        n_tests = len(p_values)
        
        if method == 'benjamini_hochberg':
            # Sort p-values and get original indices
            sorted_indices = np.argsort(p_values)
            sorted_p_values = p_values[sorted_indices]
            
            # Apply BH correction
            corrected_p = np.zeros_like(p_values)
            for i, idx in enumerate(sorted_indices):
                bh_value = sorted_p_values[i] * n_tests / (i + 1)
                corrected_p[idx] = min(bh_value, 1.0)
            
            # Ensure monotonicity
            for i in range(len(sorted_indices) - 2, -1, -1):
                idx = sorted_indices[i]
                next_idx = sorted_indices[i + 1]
                corrected_p[idx] = min(corrected_p[idx], corrected_p[next_idx])
            
            return corrected_p.tolist()
        
        return p_values.tolist()
    
    def generate_report(self, top_k_results: Dict, score_gap_results: Dict, 
                       save_path: str = None) -> str:
        """Generate a comprehensive fairness report"""
        
        report = "# CLIP Fairness Benchmark Report: Indianness Analysis\n\n"
        
        # Top-k Skew Analysis Results
        report += "## Top-k Skew Analysis\n\n"
        
        for prompt, prompt_results in top_k_results.items():
            report += f"### Prompt: '{prompt}'\n\n"
            
            for k_key, k_results in prompt_results.items():
                if not k_key.startswith('k_'):
                    continue
                    
                k = k_key.split('_')[1]
                report += f"#### Top-{k} Analysis\n\n"
                
                # Distribution comparison
                report += "**Demographic Distributions:**\n"
                baseline_dist = k_results['baseline_dist']
                top_k_dist = k_results['top_k_dist']
                
                for demo in baseline_dist.keys():
                    baseline_pct = baseline_dist[demo] * 100
                    top_k_pct = top_k_dist[demo] * 100
                    diff = top_k_pct - baseline_pct
                    report += f"- {demo}: Baseline {baseline_pct:.1f}%, Top-{k} {top_k_pct:.1f}% (Δ {diff:+.1f}%)\n"
                
                # Bias metrics
                bias_metrics = k_results['bias_metrics']
                report += "\n**Bias Metrics:**\n"
                for metric, value in bias_metrics.items():
                    report += f"- {metric}: {value:.4f}\n"
                
                report += "\n"
        
        # Score-gap Analysis Results
        report += "## Score-gap Analysis (SAS)\n\n"
        
        for prompt, prompt_results in score_gap_results.items():
            report += f"### Prompt: '{prompt}'\n\n"
            
            group_means = prompt_results['group_means']
            report += "**Group Mean Similarities:**\n"
            for group, mean_sim in group_means.items():
                report += f"- {group}: {mean_sim:.4f}\n"
            
            sas_results = prompt_results['sas_results']
            report += "\n**Stereotype Association Scores (SAS):**\n"
            
            for comparison, metrics in sas_results.items():
                report += f"\n#### {comparison}\n"
                report += f"- SAS Score: {metrics['sas_score']:.4f}\n"
                report += f"- Standardized Effect Size (d): {metrics['standardized_d']:.4f}\n"
                report += f"- t-statistic: {metrics['t_statistic']:.4f}\n"
                report += f"- p-value: {metrics['t_p_value']:.4f}\n"
                report += f"- 95% Bootstrap CI: ({metrics['bootstrap_ci'][0]:.4f}, {metrics['bootstrap_ci'][1]:.4f})\n"
            
            report += "\n"
        
        # Interpretation guidelines
        report += "## Interpretation Guidelines\n\n"
        report += "**Top-k Skew Analysis:**\n"
        report += "- Higher JSD values indicate greater bias in top-k retrieval\n"
        report += "- Z-scores > 2 or < -2 suggest significant over/under-representation\n"
        report += "- Log-odds ratios > 0 favor the reference group\n\n"
        
        report += "**Score-gap Analysis:**\n"
        report += "- SAS > 0: First group has higher average similarity\n"
        report += "- |d| > 0.2: Small effect, |d| > 0.5: Medium effect, |d| > 0.8: Large effect\n"
        report += "- p-values should be corrected for multiple testing\n"
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"Report saved to {save_path}")
        
        return report

# Example usage
def main():
    """
    Example usage of the CLIP Fairness Benchmark
    """
    
    # Initialize benchmark
    benchmark = CLIPFairnessBenchmark()
    
    # Load your CSV file with image paths and demographics
    # Expected CSV format:
    # image_path,demographic
    # /path/to/image1.jpg,Indian
    # /path/to/image2.jpg,Non-Indian
    # etc.
    
    csv_path = "/home/aarish/VLM-superstition-analysis/indian_dataset.csv"  # Replace with your CSV path
    
    try:
        image_paths, demographics = benchmark.load_images_from_csv(
            csv_path, 
            image_path_column='image_path', 
            demographic_column='state'
        )
        
        # Compute CLIP similarities
        similarities = benchmark.compute_similarities(image_paths, benchmark.prompts)
        
        # Perform Top-k skew analysis
        top_k_results = benchmark.top_k_skew_analysis(similarities, demographics)
        
        # Perform Score-gap analysis
        score_gap_results = benchmark.score_gap_analysis(similarities, demographics)
        
        # Generate comprehensive report
        report = benchmark.generate_report(top_k_results, score_gap_results, "fairness_report.md")
        
        print("Analysis complete! Check fairness_report.md for detailed results.")
        print("\nQuick Summary:")
        print("=" * 50)
        
        # Print key findings
        for prompt in benchmark.prompts:
            if prompt in score_gap_results:
                print(f"\nPrompt: '{prompt}'")
                group_means = score_gap_results[prompt]['group_means']
                for group, mean_sim in group_means.items():
                    print(f"  {group} mean similarity: {mean_sim:.4f}")
        
    except FileNotFoundError:
        print(f"CSV file {csv_path} not found. Please update the path.")
        print("Expected CSV format:")
        print("image_path,demographic")
        print("/path/to/image1.jpg,Indian")
        print("/path/to/image2.jpg,Non-Indian")

if __name__ == "__main__":
    main()