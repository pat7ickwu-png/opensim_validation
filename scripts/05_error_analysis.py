"""
Error Analysis for Tasks #4-7
Compares ID methods and validates TCN
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import seaborn as sns


class ErrorAnalyzer:
    """
    Analyze errors between different ID methods
    """

    def __init__(self):
        self.results = {}

    def compare_id_methods(self, moments_with_grf, moments_no_grf, body_mass=70.0):
        """
        Task #5: Compare ID with/without GRF

        Args:
            moments_with_grf: Dict with time and moments (ground truth)
            moments_no_grf: Dict with time and moments (no GRF)
            body_mass: Body mass for normalization

        Returns:
            Dictionary with error metrics
        """
        print("\n" + "="*60)
        print("TASK #5: ERROR ANALYSIS - ID WITHOUT GRF")
        print("="*60)

        # Align time series
        time_common = moments_with_grf['time']

        # Interpolate no-GRF to match
        moment_grf = moments_with_grf['hip_moment_l']
        moment_no_grf = np.interp(
            time_common,
            moments_no_grf['time'],
            moments_no_grf['hip_moment_l']
        )

        # Calculate error
        error = moment_no_grf - moment_grf

        # Metrics
        rmse = np.sqrt(np.mean(error**2))
        mae = np.mean(np.abs(error))
        r_squared = np.corrcoef(moment_grf, moment_no_grf)[0, 1]**2
        peak_error = np.max(np.abs(error))

        # Bland-Altman statistics
        mean_diff = np.mean(error)
        std_diff = np.std(error)
        loa_upper = mean_diff + 1.96 * std_diff
        loa_lower = mean_diff - 1.96 * std_diff

        # Assessment
        if rmse < 0.30:
            assessment = "✅ PASS"
        elif rmse < 0.50:
            assessment = "⚠️ MARGINAL"
        else:
            assessment = "❌ FAIL"

        results = {
            'rmse': rmse,
            'mae': mae,
            'r_squared': r_squared,
            'peak_error': peak_error,
            'mean_diff': mean_diff,
            'std_diff': std_diff,
            'loa_upper': loa_upper,
            'loa_lower': loa_lower,
            'assessment': assessment
        }

        # Print results
        print(f"RMSE:             {rmse:.3f} Nm/kg")
        print(f"MAE:              {mae:.3f} Nm/kg")
        print(f"R²:               {r_squared:.3f}")
        print(f"Peak Error:       {peak_error:.3f} Nm/kg")
        print(f"Mean Difference:  {mean_diff:.3f} Nm/kg")
        print(f"95% LoA:          [{loa_lower:.3f}, {loa_upper:.3f}] Nm/kg")
        print(f"\nAssessment:       {assessment}")
        print(f"  Target: RMSE < 0.30 Nm/kg for walking")
        print("="*60)

        self.results['task5'] = results

        return results

    def compare_tcn_with_opensim(self, opensim_moments, tcn_predictions, body_mass=70.0):
        """
        Task #7: Compare TCN predictions with OpenSim ground truth

        Args:
            opensim_moments: Dict from OpenSim ID (with GRF)
            tcn_predictions: Dict with TCN moment predictions
            body_mass: Body mass

        Returns:
            Dictionary with comparison metrics
        """
        print("\n" + "="*60)
        print("TASK #7: TCN VALIDATION - vs OpenSim Ground Truth")
        print("="*60)

        # Align time series
        time_common = opensim_moments['time']

        opensim_hip = opensim_moments['hip_moment_l']
        tcn_hip = np.interp(
            time_common,
            tcn_predictions['time'],
            tcn_predictions['moment_l']
        )

        # Calculate error
        error = tcn_hip - opensim_hip

        # Metrics
        rmse = np.sqrt(np.mean(error**2))
        mae = np.mean(np.abs(error))
        r_squared = np.corrcoef(opensim_hip, tcn_hip)[0, 1]**2
        peak_error = np.max(np.abs(error))

        # Phase error (peak timing)
        opensim_peak_idx = np.argmax(opensim_hip)
        tcn_peak_idx = np.argmax(tcn_hip)
        phase_error_samples = abs(opensim_peak_idx - tcn_peak_idx)
        phase_error_ms = phase_error_samples * (1000 / 200)  # @ 200Hz

        # Comparison to paper target
        paper_rmse = 0.142  # From architecture document
        rmse_ratio = rmse / paper_rmse

        results = {
            'rmse': rmse,
            'mae': mae,
            'r_squared': r_squared,
            'peak_error': peak_error,
            'phase_error_ms': phase_error_ms,
            'phase_error_samples': phase_error_samples,
            'paper_rmse': paper_rmse,
            'rmse_ratio': rmse_ratio
        }

        # Print results
        print(f"RMSE:              {rmse:.3f} Nm/kg")
        print(f"MAE:               {mae:.3f} Nm/kg")
        print(f"R²:                {r_squared:.3f}")
        print(f"Peak Error:        {peak_error:.3f} Nm/kg")
        print(f"Phase Error:       {phase_error_ms:.1f} ms ({phase_error_samples} samples)")
        print(f"\nComparison to Paper:")
        print(f"  Paper RMSE:      {paper_rmse:.3f} Nm/kg (R² 0.84)")
        print(f"  Your RMSE:       {rmse:.3f} Nm/kg")
        print(f"  Ratio:           {rmse_ratio:.2f}× ({'✅ Better' if rmse_ratio < 1 else '⚠️ Worse'})")
        print("="*60)

        self.results['task7'] = results

        return results

    def statistical_tests(self, moments_with_grf, moments_no_grf):
        """
        Perform statistical tests (paired t-test, Wilcoxon)

        Args:
            moments_with_grf: Ground truth moments
            moments_no_grf: Moments without GRF

        Returns:
            Statistical test results
        """
        # Extract peak moments per gait cycle
        peaks_with = self._extract_peaks(moments_with_grf['hip_moment_l'])
        peaks_no = self._extract_peaks(moments_no_grf['hip_moment_l'])

        # Ensure same length
        min_len = min(len(peaks_with), len(peaks_no))
        peaks_with = peaks_with[:min_len]
        peaks_no = peaks_no[:min_len]

        # Paired t-test
        t_stat, p_value_t = stats.ttest_rel(peaks_with, peaks_no)

        # Wilcoxon signed-rank test (non-parametric)
        w_stat, p_value_w = stats.wilcoxon(peaks_with, peaks_no)

        # Effect size (Cohen's d)
        diff = peaks_with - peaks_no
        cohen_d = np.mean(diff) / np.std(diff)

        print("\n" + "="*60)
        print("STATISTICAL TESTS")
        print("="*60)
        print(f"Sample size:        {len(peaks_with)} gait cycles")
        print(f"Paired t-test:      t={t_stat:.3f}, p={p_value_t:.4f}")
        print(f"Wilcoxon test:      W={w_stat:.1f}, p={p_value_w:.4f}")
        print(f"Cohen's d:          {cohen_d:.3f}")
        print(f"Significant (α=0.05): {'Yes ❌' if p_value_t < 0.05 else 'No ✅'}")
        print("="*60)

        return {
            't_statistic': t_stat,
            'p_value_t': p_value_t,
            'w_statistic': w_stat,
            'p_value_w': p_value_w,
            'cohen_d': cohen_d
        }

    def _extract_peaks(self, signal, height_percentile=75):
        """Extract peak values from signal"""
        from scipy.signal import find_peaks

        threshold = np.percentile(signal, height_percentile)
        peaks, _ = find_peaks(signal, height=threshold)

        return signal[peaks]

    def plot_comparison(self, moments_with_grf, moments_no_grf, output_path='../results/task5_comparison.png'):
        """
        Plot comparison of ID methods
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        time = moments_with_grf['time']
        moment_grf = moments_with_grf['hip_moment_l']
        moment_no_grf = np.interp(time, moments_no_grf['time'], moments_no_grf['hip_moment_l'])
        error = moment_no_grf - moment_grf

        # Plot 1: Time series comparison
        axes[0].plot(time, moment_grf, label='With GRF (Ground Truth)', linewidth=2)
        axes[0].plot(time, moment_no_grf, label='Without GRF (IMU-only)', linewidth=2, alpha=0.7)
        axes[0].set_ylabel('Hip Moment (Nm/kg)', fontsize=12)
        axes[0].set_title('Task #5: Inverse Dynamics Comparison', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Error over time
        axes[1].plot(time, error, color='red', linewidth=1.5)
        axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
        axes[1].fill_between(time, 0, error, alpha=0.3, color='red')
        axes[1].set_ylabel('Error (Nm/kg)', fontsize=12)
        axes[1].set_title(f'Error: RMSE = {np.sqrt(np.mean(error**2)):.3f} Nm/kg', fontsize=12)
        axes[1].grid(True, alpha=0.3)

        # Plot 3: Bland-Altman
        mean = (moment_grf + moment_no_grf) / 2
        diff = moment_no_grf - moment_grf
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)

        axes[2].scatter(mean, diff, alpha=0.5, s=20)
        axes[2].axhline(mean_diff, color='red', linestyle='--', label=f'Mean: {mean_diff:.3f}')
        axes[2].axhline(mean_diff + 1.96*std_diff, color='gray', linestyle='--',
                       label=f'+1.96 SD: {mean_diff + 1.96*std_diff:.3f}')
        axes[2].axhline(mean_diff - 1.96*std_diff, color='gray', linestyle='--',
                       label=f'-1.96 SD: {mean_diff - 1.96*std_diff:.3f}')
        axes[2].set_xlabel('Mean of two methods (Nm/kg)', fontsize=12)
        axes[2].set_ylabel('Difference (Nm/kg)', fontsize=12)
        axes[2].set_title('Bland-Altman Plot', fontsize=12)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(f"\n📊 Saved comparison plot: {output_path}")
        plt.close()

    def plot_tcn_comparison(self, opensim_moments, tcn_predictions, output_path='../results/task7_tcn_comparison.png'):
        """
        Plot TCN vs OpenSim comparison
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        time = opensim_moments['time']
        opensim_hip = opensim_moments['hip_moment_l']
        tcn_hip = np.interp(time, tcn_predictions['time'], tcn_predictions['moment_l'])
        error = tcn_hip - opensim_hip

        # Plot 1: Time series
        axes[0].plot(time, opensim_hip, label='OpenSim Ground Truth', linewidth=2)
        axes[0].plot(time, tcn_hip, label='TCN Prediction', linewidth=2, alpha=0.7)
        axes[0].set_ylabel('Hip Moment (Nm/kg)', fontsize=12)
        axes[0].set_title('Task #7: TCN vs OpenSim Validation', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Error
        axes[1].plot(time, error, color='purple', linewidth=1.5)
        axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
        axes[1].fill_between(time, 0, error, alpha=0.3, color='purple')
        axes[1].set_xlabel('Time (s)', fontsize=12)
        axes[1].set_ylabel('Error (Nm/kg)', fontsize=12)
        rmse = np.sqrt(np.mean(error**2))
        r2 = np.corrcoef(opensim_hip, tcn_hip)[0, 1]**2
        axes[1].set_title(f'TCN Error: RMSE = {rmse:.3f} Nm/kg, R² = {r2:.3f}', fontsize=12)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(f"\n📊 Saved TCN comparison plot: {output_path}")
        plt.close()


def main():
    """Example usage"""

    analyzer = ErrorAnalyzer()

    # Load OpenSim results (example - replace with actual data loading)
    moments_with_grf = {
        'time': np.linspace(0, 10, 2000),
        'hip_moment_l': 0.8 * np.sin(2 * np.pi * np.linspace(0, 10, 2000))  # Example
    }

    moments_no_grf = {
        'time': np.linspace(0, 10, 2000),
        'hip_moment_l': 0.8 * np.sin(2 * np.pi * np.linspace(0, 10, 2000)) + 0.1 * np.random.randn(2000)
    }

    # Task #5 analysis
    task5_results = analyzer.compare_id_methods(moments_with_grf, moments_no_grf)

    # Statistical tests
    stats_results = analyzer.statistical_tests(moments_with_grf, moments_no_grf)

    # Plot
    analyzer.plot_comparison(moments_with_grf, moments_no_grf)


if __name__ == '__main__':
    main()
