"""
Quality Control Module
Validates IMU data and OpenSim results (Task #6)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


class QualityControl:
    """
    Quality control checks for IMU data and OpenSim results
    """

    def __init__(self, config=None):
        """
        Args:
            config: Dictionary with QC thresholds
        """
        self.config = config or self._default_config()
        self.qc_results = {}

    def _default_config(self):
        """Default QC thresholds"""
        return {
            'imu_sampling_rate': 200,  # Hz
            'sampling_rate_tolerance': 0.02,  # ±2%
            'quaternion_norm_tolerance': 0.01,
            'max_acc_magnitude': 50,  # m/s² (realistic motion)
            'max_gyro_magnitude': 10,  # rad/s
            'min_trial_duration': 5,  # seconds
            'max_ik_error': 0.05,  # radians (IK RMS error)
            'max_moment_magnitude': 5.0  # Nm/kg (unrealistic if exceeded)
        }

    def check_imu_data(self, imu_data_dict):
        """
        Validate IMU data quality

        Args:
            imu_data_dict: {'pelvis': df, 'thigh_l': df, 'thigh_r': df}

        Returns:
            qc_report: Dictionary with pass/fail for each check
        """
        print("\n" + "="*60)
        print("QUALITY CONTROL: IMU DATA")
        print("="*60)

        qc_report = {
            'overall_pass': True,
            'checks': {}
        }

        for imu_name, df in imu_data_dict.items():
            print(f"\nChecking {imu_name}...")

            imu_checks = {}

            # Check 1: Sampling rate
            actual_fs = self._compute_sampling_rate(df['time'].values)
            expected_fs = self.config['imu_sampling_rate']
            tolerance = self.config['sampling_rate_tolerance']

            fs_pass = abs(actual_fs - expected_fs) / expected_fs < tolerance
            imu_checks['sampling_rate'] = {
                'pass': fs_pass,
                'actual': actual_fs,
                'expected': expected_fs
            }
            print(f"  Sampling rate: {actual_fs:.1f} Hz ({'✅' if fs_pass else '❌'})")

            # Check 2: Quaternion norms
            quat_norms = np.sqrt(
                df['quat_w']**2 + df['quat_x']**2 +
                df['quat_y']**2 + df['quat_z']**2
            )
            norm_errors = np.abs(quat_norms - 1.0)
            max_norm_error = np.max(norm_errors)
            norm_pass = max_norm_error < self.config['quaternion_norm_tolerance']

            imu_checks['quaternion_norm'] = {
                'pass': norm_pass,
                'max_error': max_norm_error,
                'threshold': self.config['quaternion_norm_tolerance']
            }
            print(f"  Quaternion norm: max error = {max_norm_error:.4f} ({'✅' if norm_pass else '❌'})")

            # Check 3: Accelerometer range
            acc_magnitude = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
            max_acc = np.max(acc_magnitude)
            acc_pass = max_acc < self.config['max_acc_magnitude']

            imu_checks['accelerometer_range'] = {
                'pass': acc_pass,
                'max_magnitude': max_acc,
                'threshold': self.config['max_acc_magnitude']
            }
            print(f"  Accelerometer: max = {max_acc:.1f} m/s² ({'✅' if acc_pass else '❌'})")

            # Check 4: Gyroscope range
            gyro_magnitude = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)
            max_gyro = np.max(gyro_magnitude)
            gyro_pass = max_gyro < self.config['max_gyro_magnitude']

            imu_checks['gyroscope_range'] = {
                'pass': gyro_pass,
                'max_magnitude': max_gyro,
                'threshold': self.config['max_gyro_magnitude']
            }
            print(f"  Gyroscope: max = {max_gyro:.1f} rad/s ({'✅' if gyro_pass else '❌'})")

            # Check 5: Data completeness (no NaNs)
            has_nans = df.isnull().any().any()
            completeness_pass = not has_nans

            imu_checks['data_completeness'] = {
                'pass': completeness_pass,
                'has_nans': has_nans
            }
            print(f"  Data completeness: ({'✅' if completeness_pass else '❌ Contains NaNs'})")

            # Check 6: Trial duration
            duration = df['time'].iloc[-1] - df['time'].iloc[0]
            duration_pass = duration >= self.config['min_trial_duration']

            imu_checks['trial_duration'] = {
                'pass': duration_pass,
                'duration': duration,
                'minimum': self.config['min_trial_duration']
            }
            print(f"  Trial duration: {duration:.1f} s ({'✅' if duration_pass else '❌'})")

            # Overall IMU pass/fail
            imu_pass = all([check['pass'] for check in imu_checks.values()])
            imu_checks['overall_pass'] = imu_pass

            qc_report['checks'][imu_name] = imu_checks

            if not imu_pass:
                qc_report['overall_pass'] = False

        print("\n" + "="*60)
        print(f"IMU DATA QC: {'✅ PASS' if qc_report['overall_pass'] else '❌ FAIL'}")
        print("="*60)

        self.qc_results['imu_data'] = qc_report

        return qc_report

    def check_ik_results(self, motion_file):
        """
        Validate IK results

        Args:
            motion_file: Path to .mot file from IK

        Returns:
            qc_report: Dictionary with IK quality metrics
        """
        print("\n" + "="*60)
        print("QUALITY CONTROL: INVERSE KINEMATICS")
        print("="*60)

        import opensim as osim

        # Load IK results
        motion = osim.TimeSeriesTable(motion_file)

        qc_report = {
            'overall_pass': True,
            'checks': {}
        }

        # Check 1: Joint angle ranges (hip flexion)
        hip_flexion_l = motion.getDependentColumn('hip_flexion_l').to_numpy()
        hip_flexion_r = motion.getDependentColumn('hip_flexion_r').to_numpy()

        hip_rom_l = np.rad2deg(np.ptp(hip_flexion_l))
        hip_rom_r = np.rad2deg(np.ptp(hip_flexion_r))

        # Walking typically has 40-60° hip ROM
        rom_pass = (30 < hip_rom_l < 80) and (30 < hip_rom_r < 80)

        qc_report['checks']['hip_rom'] = {
            'pass': rom_pass,
            'left': hip_rom_l,
            'right': hip_rom_r,
            'expected_range': '40-60° for walking'
        }
        print(f"  Hip ROM: L={hip_rom_l:.1f}°, R={hip_rom_r:.1f}° ({'✅' if rom_pass else '⚠️'})")

        # Check 2: Symmetry between left and right
        symmetry_diff = abs(hip_rom_l - hip_rom_r)
        symmetry_pass = symmetry_diff < 10  # degrees

        qc_report['checks']['symmetry'] = {
            'pass': symmetry_pass,
            'difference': symmetry_diff,
            'threshold': 10
        }
        print(f"  Hip symmetry: Δ={symmetry_diff:.1f}° ({'✅' if symmetry_pass else '⚠️'})")

        # Check 3: Smoothness (jerk)
        time = np.array(motion.getIndependentColumn())
        dt = np.mean(np.diff(time))

        vel_l = np.gradient(hip_flexion_l, dt)
        acc_l = np.gradient(vel_l, dt)
        jerk_l = np.gradient(acc_l, dt)
        jerk_rms = np.sqrt(np.mean(jerk_l**2))

        # Low jerk indicates smooth motion
        smoothness_pass = jerk_rms < 100  # rad/s³

        qc_report['checks']['smoothness'] = {
            'pass': smoothness_pass,
            'jerk_rms': jerk_rms,
            'threshold': 100
        }
        print(f"  Motion smoothness: jerk RMS={jerk_rms:.1f} rad/s³ ({'✅' if smoothness_pass else '⚠️'})")

        qc_report['overall_pass'] = rom_pass and smoothness_pass

        print("="*60)
        print(f"IK QC: {'✅ PASS' if qc_report['overall_pass'] else '⚠️ REVIEW'}")
        print("="*60)

        self.qc_results['ik_results'] = qc_report

        return qc_report

    def check_id_results(self, moments_file, body_mass=70.0):
        """
        Validate ID results

        Args:
            moments_file: Path to .sto file from ID
            body_mass: Body mass in kg

        Returns:
            qc_report: Dictionary with ID quality metrics
        """
        print("\n" + "="*60)
        print("QUALITY CONTROL: INVERSE DYNAMICS")
        print("="*60)

        import opensim as osim

        # Load ID results
        moments = osim.TimeSeriesTable(moments_file)

        qc_report = {
            'overall_pass': True,
            'checks': {}
        }

        # Extract hip moments
        hip_moment_l = moments.getDependentColumn('hip_flexion_l_moment').to_numpy()
        hip_moment_r = moments.getDependentColumn('hip_flexion_r_moment').to_numpy()

        # Normalize by body mass
        hip_moment_l_norm = hip_moment_l / body_mass
        hip_moment_r_norm = hip_moment_r / body_mass

        # Check 1: Moment magnitude (realistic range)
        max_moment_l = np.max(np.abs(hip_moment_l_norm))
        max_moment_r = np.max(np.abs(hip_moment_r_norm))

        magnitude_pass = (max_moment_l < self.config['max_moment_magnitude'] and
                         max_moment_r < self.config['max_moment_magnitude'])

        qc_report['checks']['moment_magnitude'] = {
            'pass': magnitude_pass,
            'max_left': max_moment_l,
            'max_right': max_moment_r,
            'threshold': self.config['max_moment_magnitude']
        }
        print(f"  Hip moment magnitude: L={max_moment_l:.2f}, R={max_moment_r:.2f} Nm/kg ({'✅' if magnitude_pass else '❌'})")

        # Check 2: No NaNs or Infs
        has_invalid = (np.isnan(hip_moment_l).any() or np.isnan(hip_moment_r).any() or
                      np.isinf(hip_moment_l).any() or np.isinf(hip_moment_r).any())

        validity_pass = not has_invalid

        qc_report['checks']['data_validity'] = {
            'pass': validity_pass,
            'has_invalid': has_invalid
        }
        print(f"  Data validity: ({'✅' if validity_pass else '❌ Contains NaN/Inf'})")

        # Check 3: Peak moment timing (should occur mid-stance for walking)
        time = np.array(moments.getIndependentColumn())
        duration = time[-1] - time[0]

        peak_idx_l = np.argmax(hip_moment_l_norm)
        peak_time_l = time[peak_idx_l]
        peak_phase_l = (peak_time_l - time[0]) / duration

        # For walking, peak hip moment should be ~20-40% of gait cycle
        timing_pass = 0.1 < peak_phase_l < 0.6

        qc_report['checks']['peak_timing'] = {
            'pass': timing_pass,
            'peak_phase': peak_phase_l,
            'expected': '0.2-0.4 for walking'
        }
        print(f"  Peak timing: {peak_phase_l:.2%} of cycle ({'✅' if timing_pass else '⚠️'})")

        qc_report['overall_pass'] = magnitude_pass and validity_pass

        print("="*60)
        print(f"ID QC: {'✅ PASS' if qc_report['overall_pass'] else '❌ FAIL'}")
        print("="*60)

        self.qc_results['id_results'] = qc_report

        return qc_report

    def _compute_sampling_rate(self, time_array):
        """Compute actual sampling rate from timestamps"""
        dt = np.diff(time_array)
        fs = 1.0 / np.median(dt)
        return fs

    def generate_qc_report(self, output_path='../reports/qc_report.txt'):
        """
        Generate text summary of all QC checks

        Args:
            output_path: Path to output report
        """
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("QUALITY CONTROL REPORT\n")
            f.write("="*60 + "\n\n")

            for section, results in self.qc_results.items():
                f.write(f"\n{section.upper()}\n")
                f.write("-"*60 + "\n")

                if 'checks' in results:
                    for check_name, check_data in results['checks'].items():
                        if isinstance(check_data, dict) and 'pass' in check_data:
                            status = "PASS" if check_data['pass'] else "FAIL"
                            f.write(f"{check_name}: {status}\n")
                            for key, value in check_data.items():
                                if key != 'pass':
                                    f.write(f"  {key}: {value}\n")

                f.write(f"\nOverall: {'PASS' if results['overall_pass'] else 'FAIL'}\n")

        print(f"\n📄 QC report saved: {output_path}")

    def plot_qc_summary(self, output_path='../reports/qc_summary.png'):
        """
        Plot visual QC summary

        Args:
            output_path: Path to output plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Collect all checks
        all_checks = []
        statuses = []

        for section, results in self.qc_results.items():
            if 'checks' in results:
                for check_name, check_data in results['checks'].items():
                    if isinstance(check_data, dict) and 'pass' in check_data:
                        all_checks.append(f"{section}\n{check_name}")
                        statuses.append(1 if check_data['pass'] else 0)

        # Plot
        colors = ['green' if s == 1 else 'red' for s in statuses]
        y_pos = np.arange(len(all_checks))

        ax.barh(y_pos, statuses, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(all_checks, fontsize=9)
        ax.set_xlabel('Status (1=Pass, 0=Fail)', fontsize=12)
        ax.set_title('Quality Control Summary', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1.2])
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        print(f"📊 QC summary plot saved: {output_path}")
        plt.close()


def main():
    """Example usage"""

    qc = QualityControl()

    # Check IMU data
    from data_conversion import LPMSDataConverter
    converter = LPMSDataConverter()

    subject_id = 'subject01'
    trial_id = 'trial01_walking'

    imu_data = {}
    for imu_id, imu_name in enumerate(['pelvis', 'thigh_l', 'thigh_r']):
        csv_path = f'../data/raw/{subject_id}/{trial_id}_imu_{imu_id}.csv'
        imu_data[imu_name] = converter.load_lpms_csv(csv_path, imu_id)

    qc.check_imu_data(imu_data)

    # Check IK results
    ik_file = f'../data/processed/{subject_id}/{trial_id}_IK.mot'
    qc.check_ik_results(ik_file)

    # Check ID results
    id_file = f'../results/{subject_id}/{trial_id}_ID_with_grf.sto'
    qc.check_id_results(id_file, body_mass=70.0)

    # Generate reports
    qc.generate_qc_report()
    qc.plot_qc_summary()


if __name__ == '__main__':
    main()
