"""
Main Pipeline Orchestration
Runs complete OpenSim validation workflow (Tasks #1-7)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import argparse
from datetime import datetime

# Import all modules
from data_conversion import LPMSDataConverter
from preprocessing import DataPreprocessor
from opensim_ik import OpenSimIK
from opensim_id import OpenSimID
from error_analysis import ErrorAnalyzer
from quality_control import QualityControl
from reporting import ValidationReporter


class ValidationPipeline:
    """
    Complete OpenSim validation pipeline orchestrator
    """

    def __init__(self, config_path='../config/pipeline_config.json'):
        """
        Args:
            config_path: Path to pipeline configuration JSON
        """
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.project_root = Path(self.config['project_root'])
        self.results = {}

        # Initialize modules
        self.converter = LPMSDataConverter(
            config_path=self.project_root / self.config['calibration_file']
        )

        self.preprocessor = DataPreprocessor(
            imu_fs=self.config['imu_sampling_rate'],
            grf_fs=self.config['grf_sampling_rate']
        )

        self.ik = OpenSimIK(
            model_path=self.project_root / self.config['opensim_model']
        )

        self.id_tool = OpenSimID(
            model_path=self.project_root / self.config['opensim_model']
        )

        self.analyzer = ErrorAnalyzer()

        self.qc = QualityControl(config=self.config.get('qc_thresholds'))

        self.reporter = ValidationReporter(project_root=self.project_root)

    def run_full_validation(self, subject_id, trial_id, body_mass=70.0):
        """
        Run complete validation pipeline for one subject/trial

        Args:
            subject_id: Subject identifier
            trial_id: Trial identifier
            body_mass: Subject body mass (kg)

        Returns:
            results: Dictionary with all results
        """
        print("\n" + "="*80)
        print(f"OPENSIM VALIDATION PIPELINE - {subject_id}/{trial_id}")
        print("="*80)

        timestamp_start = datetime.now()

        # Setup paths
        raw_dir = self.project_root / 'data' / 'raw' / subject_id
        processed_dir = self.project_root / 'data' / 'processed' / subject_id
        results_dir = self.project_root / 'results' / subject_id

        processed_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        try:
            # ==================================================================
            # TASK #1: Data Conversion (LPMS-IG1 to OpenSim)
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #1: DATA CONVERSION")
            print("="*80)

            imu_data = {}
            for imu_id, imu_name in enumerate(['pelvis', 'thigh_l', 'thigh_r']):
                csv_path = raw_dir / f'{trial_id}_imu_{imu_id}.csv'
                print(f"Loading {imu_name} from {csv_path}...")
                imu_data[imu_name] = self.converter.load_lpms_csv(str(csv_path), imu_id)

            # Export to OpenSim .sto format (without sync)
            orientations_raw = processed_dir / f'{trial_id}_orientations_raw.sto'
            self.converter.to_opensim_sto(imu_data, str(orientations_raw))

            # ==================================================================
            # TASK #2: Preprocessing and Synchronization
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #2: PREPROCESSING & SYNCHRONIZATION")
            print("="*80)

            # Load GRF data
            grf_csv = raw_dir / f'{trial_id}_forceplate.csv'
            grf_data = self.preprocessor.load_force_plate_data(str(grf_csv))

            # Synchronize IMU and GRF
            time_offset = self.preprocessor.synchronize_streams(
                imu_data['pelvis'], grf_data, method='cross_correlation'
            )

            # Apply sync offset
            imu_data_synced = self.preprocessor.apply_sync_offset(imu_data, time_offset)

            # Filter IMU data
            for imu_name in imu_data_synced:
                imu_data_synced[imu_name] = self.preprocessor.filter_imu_data(
                    imu_data_synced[imu_name],
                    cutoff_hz=self.config['filter_cutoff']
                )

            # Detect gait events
            gait_events = self.preprocessor.detect_gait_events(grf_data)

            # Export synchronized data
            orientations_synced = processed_dir / f'{trial_id}_orientations_synced.sto'
            self.converter.to_opensim_sto(imu_data_synced, str(orientations_synced))

            # Export GRF to .mot
            grf_mot = processed_dir / f'{trial_id}_grf_right.mot'
            self.preprocessor.export_grf_to_mot(grf_data, str(grf_mot), side='right')

            # Quality check: IMU data
            qc_imu = self.qc.check_imu_data(imu_data_synced)

            if not qc_imu['overall_pass']:
                print("\n⚠️ WARNING: IMU data failed QC checks!")
                print("Continuing with analysis, but results may be unreliable.")

            # ==================================================================
            # TASK #3: Inverse Kinematics
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #3: INVERSE KINEMATICS")
            print("="*80)

            ik_output = processed_dir / f'{trial_id}_IK.mot'

            motion = self.ik.run_ik(
                str(orientations_synced),
                str(ik_output),
                time_range=None
            )

            if motion is None:
                raise RuntimeError("IK failed - cannot continue pipeline")

            # Quality check: IK results
            qc_ik = self.qc.check_ik_results(str(ik_output))

            # ==================================================================
            # TASK #4: Inverse Dynamics WITH GRF (Real-time validation)
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #4: INVERSE DYNAMICS WITH GRF")
            print("="*80)

            # Create external loads XML (needed by OpenSim)
            grf_xml = self._create_external_loads_xml(grf_mot, results_dir / f'{trial_id}_grf.xml')

            id_with_grf_output = results_dir / f'{trial_id}_ID_with_grf.sto'

            moments_with_grf, time_per_frame = self.id_tool.run_id_with_grf(
                str(ik_output),
                str(grf_xml),
                str(id_with_grf_output)
            )

            if moments_with_grf is None:
                raise RuntimeError("ID with GRF failed")

            # Extract hip moments
            data_with_grf = self.id_tool.extract_hip_moments(moments_with_grf, body_mass)

            # Quality check: ID results
            qc_id = self.qc.check_id_results(str(id_with_grf_output), body_mass)

            # Store Task #4 results
            self.results['task4'] = {
                'time': data_with_grf['time'],
                'hip_moment_l': data_with_grf['hip_moment_l'],
                'hip_moment_r': data_with_grf['hip_moment_r'],
                'time_per_frame': time_per_frame,
                'real_time_capable': time_per_frame < 5.0
            }

            # ==================================================================
            # TASK #5: Inverse Dynamics WITHOUT GRF (Error analysis)
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #5: INVERSE DYNAMICS WITHOUT GRF")
            print("="*80)

            id_no_grf_output = results_dir / f'{trial_id}_ID_no_grf.sto'

            moments_no_grf = self.id_tool.run_id_without_grf(
                str(ik_output),
                str(id_no_grf_output)
            )

            if moments_no_grf is None:
                raise RuntimeError("ID without GRF failed")

            # Extract hip moments
            data_no_grf = self.id_tool.extract_hip_moments(moments_no_grf, body_mass)

            # Error analysis
            task5_results = self.analyzer.compare_id_methods(
                data_with_grf, data_no_grf, body_mass
            )

            # Statistical tests
            stats_results = self.analyzer.statistical_tests(data_with_grf, data_no_grf)

            # Plot comparison
            self.analyzer.plot_comparison(
                data_with_grf, data_no_grf,
                output_path=results_dir / f'{trial_id}_task5_comparison.png'
            )

            # Store Task #5 results
            self.results['task5'] = task5_results
            self.results['task5']['time'] = data_with_grf['time']
            self.results['task5']['moment_with_grf'] = data_with_grf['hip_moment_l']
            self.results['task5']['moment_no_grf'] = data_no_grf['hip_moment_l']
            self.results['task5']['statistics'] = stats_results

            # ==================================================================
            # TASK #6: Real IMU Data Validation (already done above!)
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #6: REAL IMU DATA VALIDATION")
            print("="*80)
            print("✅ Task #6 completed during Tasks #1-5 using real LPMS-IG1 data")

            # ==================================================================
            # TASK #7: TCN Validation (if TCN predictions available)
            # ==================================================================
            print("\n" + "="*80)
            print("TASK #7: TCN VALIDATION")
            print("="*80)

            tcn_predictions_file = raw_dir / f'{trial_id}_tcn_predictions.csv'

            if tcn_predictions_file.exists():
                # Load TCN predictions
                tcn_df = pd.read_csv(tcn_predictions_file)

                tcn_predictions = {
                    'time': tcn_df['time'].values,
                    'moment_l': tcn_df['hip_moment_l'].values
                }

                # Compare with OpenSim
                task7_results = self.analyzer.compare_tcn_with_opensim(
                    data_with_grf, tcn_predictions, body_mass
                )

                # Plot comparison
                self.analyzer.plot_tcn_comparison(
                    data_with_grf, tcn_predictions,
                    output_path=results_dir / f'{trial_id}_task7_tcn_comparison.png'
                )

                # Store Task #7 results
                self.results['task7'] = task7_results
                self.results['task7']['time'] = data_with_grf['time']
                self.results['task7']['opensim_moment'] = data_with_grf['hip_moment_l']
                self.results['task7']['tcn_moment'] = np.interp(
                    data_with_grf['time'],
                    tcn_predictions['time'],
                    tcn_predictions['moment_l']
                )
            else:
                print("⚠️ TCN predictions file not found - skipping Task #7")
                print(f"Expected: {tcn_predictions_file}")

            # ==================================================================
            # Quality Control Summary
            # ==================================================================
            self.results['qc'] = {
                'imu_data': qc_imu,
                'ik_results': qc_ik,
                'id_results': qc_id
            }

            self.qc.qc_results = self.results['qc']
            self.qc.generate_qc_report(
                output_path=results_dir / f'{trial_id}_qc_report.txt'
            )
            self.qc.plot_qc_summary(
                output_path=results_dir / f'{trial_id}_qc_summary.png'
            )

            # ==================================================================
            # Generate Reports
            # ==================================================================
            print("\n" + "="*80)
            print("GENERATING REPORTS")
            print("="*80)

            # PDF report
            pdf_path = self.reporter.generate_full_report(
                self.results,
                subject_id,
                output_filename=f'{subject_id}_{trial_id}_validation_report.pdf'
            )

            # Excel export
            excel_path = self.reporter.export_results_to_excel(
                self.results,
                subject_id,
                output_filename=f'{subject_id}_{trial_id}_results.xlsx'
            )

            # ==================================================================
            # Summary
            # ==================================================================
            timestamp_end = datetime.now()
            elapsed = (timestamp_end - timestamp_start).total_seconds()

            print("\n" + "="*80)
            print("VALIDATION PIPELINE COMPLETE")
            print("="*80)
            print(f"Total elapsed time: {elapsed:.1f} seconds")
            print(f"\nTask #4: Real-time ID with GRF")
            print(f"  Time per frame: {self.results['task4']['time_per_frame']:.2f} ms")
            print(f"  Status: {'✅ PASS' if self.results['task4']['real_time_capable'] else '❌ FAIL'}")

            print(f"\nTask #5: ID without GRF")
            print(f"  RMSE: {self.results['task5']['rmse']:.3f} Nm/kg")
            print(f"  Assessment: {self.results['task5']['assessment']}")

            if 'task7' in self.results:
                print(f"\nTask #7: TCN Validation")
                print(f"  RMSE: {self.results['task7']['rmse']:.3f} Nm/kg")
                print(f"  vs Paper: {self.results['task7']['rmse_ratio']:.2f}×")

            print(f"\nReports generated:")
            print(f"  PDF: {pdf_path}")
            print(f"  Excel: {excel_path}")
            print("="*80)

            return self.results

        except Exception as e:
            print(f"\n❌ PIPELINE FAILED: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _create_external_loads_xml(self, grf_mot_path, output_xml_path):
        """
        Create OpenSim external loads XML file for GRF

        Args:
            grf_mot_path: Path to GRF .mot file
            output_xml_path: Path for output XML

        Returns:
            Path to XML file
        """
        xml_content = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
    <ExternalLoads name="right_foot_grf">
        <objects>
            <ExternalForce name="right_foot">
                <applied_to_body>calcn_r</applied_to_body>
                <force_expressed_in_body>ground</force_expressed_in_body>
                <point_expressed_in_body>ground</point_expressed_in_body>
                <force_identifier>ground_force_right_v</force_identifier>
                <point_identifier>ground_force_right_p</point_identifier>
                <torque_identifier>ground_torque_right_</torque_identifier>
            </ExternalForce>
        </objects>
        <datafile>{grf_mot_path.name}</datafile>
    </ExternalLoads>
</OpenSimDocument>
"""

        with open(output_xml_path, 'w') as f:
            f.write(xml_content)

        return output_xml_path

    def batch_process_subjects(self, subjects_config_path='../config/subjects.json'):
        """
        Batch process multiple subjects/trials

        Args:
            subjects_config_path: Path to subjects configuration JSON

        Returns:
            Dictionary with results for all subjects
        """
        with open(subjects_config_path, 'r') as f:
            subjects_config = json.load(f)

        all_results = {}

        for subject in subjects_config['subjects']:
            subject_id = subject['subject_id']
            body_mass = subject.get('body_mass', 70.0)

            for trial in subject['trials']:
                trial_id = trial['trial_id']

                print(f"\n\n{'#'*80}")
                print(f"Processing: {subject_id} / {trial_id}")
                print(f"{'#'*80}\n")

                results = self.run_full_validation(subject_id, trial_id, body_mass)

                if results is not None:
                    all_results[f'{subject_id}_{trial_id}'] = results

        # Generate summary across all subjects
        self._generate_batch_summary(all_results)

        return all_results

    def _generate_batch_summary(self, all_results):
        """Generate summary report across all subjects"""
        summary_data = []

        for trial_key, results in all_results.items():
            summary_data.append({
                'Trial': trial_key,
                'Task4_TimePerFrame_ms': results['task4']['time_per_frame'],
                'Task4_RealTime': results['task4']['real_time_capable'],
                'Task5_RMSE': results['task5']['rmse'],
                'Task5_Assessment': results['task5']['assessment'],
                'Task7_RMSE': results.get('task7', {}).get('rmse', np.nan),
                'Task7_RMSERatio': results.get('task7', {}).get('rmse_ratio', np.nan)
            })

        df_summary = pd.DataFrame(summary_data)

        # Save summary
        summary_path = self.project_root / 'reports' / 'batch_summary.csv'
        df_summary.to_csv(summary_path, index=False)

        print(f"\n📊 Batch summary saved: {summary_path}")

        # Print summary statistics
        print("\n" + "="*80)
        print("BATCH SUMMARY STATISTICS")
        print("="*80)
        print(f"\nTask #4 (Real-time ID with GRF):")
        print(f"  Mean time per frame: {df_summary['Task4_TimePerFrame_ms'].mean():.2f} ms")
        print(f"  Real-time capable: {df_summary['Task4_RealTime'].sum()}/{len(df_summary)} trials")

        print(f"\nTask #5 (ID without GRF):")
        print(f"  Mean RMSE: {df_summary['Task5_RMSE'].mean():.3f} Nm/kg")
        print(f"  PASS rate: {(df_summary['Task5_Assessment'].str.contains('PASS').sum()}/{len(df_summary)})")

        if 'Task7_RMSE' in df_summary.columns:
            print(f"\nTask #7 (TCN Validation):")
            print(f"  Mean RMSE: {df_summary['Task7_RMSE'].mean():.3f} Nm/kg")
            print(f"  Mean ratio vs paper: {df_summary['Task7_RMSERatio'].mean():.2f}×")
        print("="*80)


def main():
    """Main entry point with CLI"""

    parser = argparse.ArgumentParser(description='OpenSim Validation Pipeline')
    parser.add_argument('--config', type=str, default='../config/pipeline_config.json',
                       help='Path to pipeline configuration JSON')
    parser.add_argument('--subject', type=str, help='Subject ID (single subject mode)')
    parser.add_argument('--trial', type=str, help='Trial ID (single subject mode)')
    parser.add_argument('--mass', type=float, default=70.0, help='Body mass in kg')
    parser.add_argument('--batch', action='store_true', help='Batch mode (process all subjects)')
    parser.add_argument('--subjects-config', type=str, default='../config/subjects.json',
                       help='Path to subjects configuration (batch mode)')

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = ValidationPipeline(config_path=args.config)

    if args.batch:
        # Batch processing mode
        print("Running in BATCH mode...")
        pipeline.batch_process_subjects(args.subjects_config)
    else:
        # Single subject mode
        if not args.subject or not args.trial:
            print("Error: --subject and --trial required in single subject mode")
            parser.print_help()
            return

        pipeline.run_full_validation(args.subject, args.trial, args.mass)


if __name__ == '__main__':
    main()
