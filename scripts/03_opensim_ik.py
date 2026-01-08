"""
OpenSim Inverse Kinematics Wrapper
Runs IK on IMU orientation data
"""

import opensim as osim
import numpy as np
from pathlib import Path
import time


class OpenSimIK:
    """
    Wrapper for OpenSim Inverse Kinematics with IMU data
    """

    def __init__(self, model_path, ik_setup_template_path=None):
        """
        Args:
            model_path: Path to OpenSim model (.osim)
            ik_setup_template_path: Path to IK setup XML template
        """
        self.model_path = model_path
        self.model = osim.Model(model_path)
        self.ik_setup_template = ik_setup_template_path

    def run_ik(self, orientation_file, output_motion_file, time_range=None):
        """
        Run inverse kinematics

        Args:
            orientation_file: Path to .sto file with IMU orientations
            output_motion_file: Path for output .mot file
            time_range: (start, end) time in seconds, or None for full trial

        Returns:
            motion: TimeSeriesTable with joint angles
        """
        print(f"\nRunning Inverse Kinematics...")
        print(f"  Model: {self.model_path}")
        print(f"  Orientations: {orientation_file}")

        # Create IK tool
        ik_tool = osim.InverseKinematicsTool()

        # Set model
        ik_tool.setModel(self.model)

        # Set orientation data
        ik_tool.setOrientationsFileName(orientation_file)

        # Set time range
        if time_range is not None:
            ik_tool.setStartTime(time_range[0])
            ik_tool.setEndTime(time_range[1])

        # Set output
        ik_tool.setOutputMotionFileName(output_motion_file)

        # Configure IK tasks (IMU-based)
        self._configure_ik_tasks(ik_tool)

        # Set accuracy
        ik_tool.setAccuracy(1e-5)

        # Run
        start_time = time.time()
        success = ik_tool.run()
        elapsed = time.time() - start_time

        if success:
            print(f"  ✅ IK completed in {elapsed:.2f}s")
        else:
            print(f"  ❌ IK failed")
            return None

        # Load results
        motion = osim.TimeSeriesTable(output_motion_file)

        return motion

    def _configure_ik_tasks(self, ik_tool):
        """
        Configure IK orientation tasks for IMUs
        """
        # Create task set
        task_set = osim.IKTaskSet()

        # Pelvis IMU task
        pelvis_task = osim.IKOrientationTask()
        pelvis_task.setName('pelvis_imu')
        pelvis_task.setApply(True)
        pelvis_task.setWeight(1.0)
        task_set.cloneAndAppend(pelvis_task)

        # Left thigh IMU task
        thigh_l_task = osim.IKOrientationTask()
        thigh_l_task.setName('femur_l_imu')
        thigh_l_task.setApply(True)
        thigh_l_task.setWeight(1.0)
        task_set.cloneAndAppend(thigh_l_task)

        # Right thigh IMU task
        thigh_r_task = osim.IKOrientationTask()
        thigh_r_task.setName('femur_r_imu')
        thigh_r_task.setApply(True)
        thigh_r_task.setWeight(1.0)
        task_set.cloneAndAppend(thigh_r_task)

        # Set task set
        ik_tool.setIKTaskSet(task_set)

    def batch_process(self, input_dir, output_dir):
        """
        Process multiple trials

        Args:
            input_dir: Directory with .sto orientation files
            output_dir: Directory for output .mot files
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        sto_files = list(Path(input_dir).glob('*.sto'))

        print(f"\nBatch processing {len(sto_files)} trials...")

        results = []
        for sto_file in sto_files:
            trial_name = sto_file.stem
            output_file = Path(output_dir) / f'{trial_name}_IK.mot'

            motion = self.run_ik(str(sto_file), str(output_file))

            if motion is not None:
                results.append({
                    'trial': trial_name,
                    'success': True,
                    'output': str(output_file)
                })
            else:
                results.append({
                    'trial': trial_name,
                    'success': False,
                    'output': None
                })

        # Summary
        success_count = sum([r['success'] for r in results])
        print(f"\n✅ Batch IK complete: {success_count}/{len(sto_files)} successful")

        return results


def main():
    """Example usage"""

    # Initialize IK
    ik = OpenSimIK(
        model_path='../models/rajagopal_imu.osim'
    )

    # Single trial
    subject_id = 'subject01'
    trial_id = 'trial01_walking'

    orientation_file = f'../data/processed/{subject_id}/{trial_id}_orientations_synced.sto'
    output_file = f'../data/processed/{subject_id}/{trial_id}_IK.mot'

    motion = ik.run_ik(orientation_file, output_file)

    # Extract hip angles
    if motion is not None:
        hip_flexion_l = motion.getDependentColumn('hip_flexion_l').to_numpy()
        print(f"\nHip flexion ROM: {np.rad2deg(np.ptp(hip_flexion_l)):.1f}°")


if __name__ == '__main__':
    main()
