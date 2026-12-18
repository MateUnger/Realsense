import numpy as np
import matplotlib.pyplot as plt
from Util.util import (
    get_segment_vectors,
    get_segment_borders,
    angle_between_vectors,
    fill_short_runs,
    GaitEvent,
    estimate_speed_threshold,
    get_gait_events,
    get_ankle_speed,
    get_keypoint_position_mask,
    GaitCycle,
    get_gait_cycles,
    detect_t_pose_end,
)


def get_trunk_angle_and_movement_mask(
    keypoints: np.ndarray, labels: list, baseline_end: float, threshold: float, min_lean_time: float
):
    """
    Calculates the angle of the trunk vectors (mid_hip -> mid_shoulder) compared to their baseline mean (sitting).
    Also creates an upright mask indicating when the lean angle is less than threshold.

    Args:
        keypoints: keypoint data (n_frames, n_kpts, n_dims)
        labels: labels for the keypoints
        baseline_end: end of the baseline period (in samples)
        threshold: limit (in degrees) above which leaning/movement is detected
        min_lean_time: duration of time (in seconds) below which leaning/movement is considered noise
    """
    trunk_vectors = get_segment_vectors(
        keypoints, labels, start_kpt_name="mid_hip", end_kpt_name="mid_shoulder"
    )
    trunk_vector_baseline = np.nanmean(trunk_vectors[:baseline_end], axis=0)
    trunk_angles = np.array(
        [
            angle_between_vectors(trunk_vector, trunk_vector_baseline)
            for trunk_vector in trunk_vectors
        ]
    )
    trunk_angle_baseline = np.nanmean(trunk_angles[:baseline_end])
    upright_mask = (trunk_angles - trunk_angle_baseline) < threshold

    upright_mask = fill_short_runs(upright_mask, value=1, min_length=min_lean_time).astype(bool)
    upright_mask = fill_short_runs(upright_mask, value=0, min_length=min_lean_time).astype(bool)

    return trunk_angles, upright_mask


def get_step_and_stride_parameters(
    gait_events: list[GaitEvent],
    gait_cycles: list[GaitCycle],
    start: int,
    end: int,
):
    """
    Steps and strides between frames start and end. A step is an initial contact (IC) inside
    the range. A stride is a valid gait cycle (see get_gait_cycles and GaitCycle.valid in
    util) whose IC0 and IC2 are both inside the range.

    Returns:
        number of steps, mean stride time (s), mean stride length (m), mean stride velocity (m/s);
        the stride means are NaN if there is no complete stride in the range
    """
    initial_contacts = [
        event for event in gait_events if event.type == "IC" and start <= event.frame < end
    ]
    strides = [
        gait_cycle
        for gait_cycle in gait_cycles
        if gait_cycle.valid and start <= gait_cycle.IC0.frame and gait_cycle.IC2.frame < end
    ]

    if not strides:
        return len(initial_contacts), np.nan, np.nan, np.nan
    return (
        len(initial_contacts),
        np.mean([stride.parameters.stride_time for stride in strides]),
        np.nanmean([stride.parameters.stride_length for stride in strides]),
        np.nanmean([stride.parameters.stride_velocity for stride in strides]),
    )


class TimedUpAndGo:
    def __init__(self, start, end):
        self.start = start
        self.end = end
        # phase boundaries (frames) and durations (seconds), set by set_sit_stand_phases
        self.stand_up_start = None
        self.stand_up_end = None
        self.sit_down_start = None
        self.sit_down_end = None
        self.stand_up_duration = np.nan
        self.sit_down_duration = np.nan
        # trunk bending per phase (degrees, degrees/s), set by set_trunk_bending
        self.stand_up_max_trunk_angle = np.nan
        self.stand_up_max_trunk_angular_velocity = np.nan
        self.sit_down_max_trunk_angle = np.nan
        self.sit_down_max_trunk_angular_velocity = np.nan
        # mid_shoulder speed per phase (m/s), set by set_shoulder_velocity
        self.stand_up_max_shoulder_velocity = np.nan
        self.sit_down_max_shoulder_velocity = np.nan
        # turn at the far end and turn before sitting down: boundaries (frames), durations
        # (seconds) and number of steps, set by set_turn_phases and set_turn_steps
        self.turn_start = None
        self.turn_end = None
        self.turn_to_sit_start = None
        self.turn_to_sit_end = None
        self.turn_duration = np.nan
        self.turn_to_sit_duration = np.nan
        self.turn_steps = None
        self.turn_to_sit_steps = None
        # walking out (stand up -> turn) and walking back (turn -> turn to sit): boundaries
        # (frames), durations (seconds), number of steps, mean stride time (s), length (m) and
        # velocity (m/s), max trunk angle (degrees), set by set_walking_phases and
        # set_walking_parameters
        self.walk_out_start = None
        self.walk_out_end = None
        self.walk_back_start = None
        self.walk_back_end = None
        self.walk_out_duration = np.nan
        self.walk_back_duration = np.nan
        self.walk_out_steps = None
        self.walk_back_steps = None
        self.walk_out_stride_time = np.nan
        self.walk_back_stride_time = np.nan
        self.walk_out_stride_length = np.nan
        self.walk_back_stride_length = np.nan
        self.walk_out_stride_velocity = np.nan
        self.walk_back_stride_velocity = np.nan
        self.walk_out_max_trunk_angle = np.nan
        self.walk_back_max_trunk_angle = np.nan

    def set_sit_stand_phases(self, sit_mask: np.ndarray, stand_mask: np.ndarray, fps: float):
        """
        Standing up: from the end of the sitting period at the start of the TUG to the first
        standing frame. Sitting down: from the end of the last standing period to the end of the
        TUG (start of the next sitting period).

        Args:
            sit_mask: sitting mask of the whole recording
            stand_mask: standing mask of the whole recording
            fps: sampling rate in Hz
        """
        sitting_segments = get_segment_borders(sit_mask[self.start : self.end])
        standing_segments = get_segment_borders(stand_mask[self.start : self.end])
        if not sitting_segments or not standing_segments:
            return  # no sitting or standing found in this TUG, durations stay NaN

        self.stand_up_start = self.start + sitting_segments[0][1]
        self.stand_up_end = self.start + standing_segments[0][0]
        self.sit_down_start = self.start + standing_segments[-1][1]
        self.sit_down_end = self.end

        self.stand_up_duration = (self.stand_up_end - self.stand_up_start) / fps
        self.sit_down_duration = (self.sit_down_end - self.sit_down_start) / fps

    def set_trunk_bending(self, trunk_angles: np.ndarray, fps: float):
        """
        Maximum trunk bending angle and maximum (absolute) trunk angular velocity during the
        standing up and sitting down phases. Call set_sit_stand_phases first.

        Args:
            trunk_angles: trunk angle (degrees) relative to the sitting baseline, whole recording
            fps: sampling rate in Hz
        """
        # velocity over the whole recording, so the phase edges get proper central differences
        trunk_angular_velocity = np.gradient(trunk_angles) * fps

        if self.stand_up_start is not None:
            stand_up_frames = slice(self.stand_up_start, self.stand_up_end)
            self.stand_up_max_trunk_angle = np.nanmax(trunk_angles[stand_up_frames])
            self.stand_up_max_trunk_angular_velocity = np.nanmax(
                np.abs(trunk_angular_velocity[stand_up_frames])
            )
        if self.sit_down_start is not None:
            sit_down_frames = slice(self.sit_down_start, self.sit_down_end)
            self.sit_down_max_trunk_angle = np.nanmax(trunk_angles[sit_down_frames])
            self.sit_down_max_trunk_angular_velocity = np.nanmax(
                np.abs(trunk_angular_velocity[sit_down_frames])
            )

    def set_shoulder_velocity(self, keypoints: np.ndarray, labels: list, fps: float):
        """
        Maximum 3D speed of the mid_shoulder keypoint during the standing up and sitting down
        phases. Call set_sit_stand_phases first.

        Args:
            keypoints: keypoint data of the whole recording (n_frames, n_kpts, n_dims)
            labels: labels for the keypoints
            fps: sampling rate in Hz
        """
        # speed over the whole recording, so the phase edges get proper central differences
        shoulder_position = keypoints[:, labels.index("mid_shoulder"), :]
        shoulder_speed = np.linalg.norm(np.gradient(shoulder_position, axis=0), axis=1) * fps

        if self.stand_up_start is not None:
            self.stand_up_max_shoulder_velocity = np.nanmax(
                shoulder_speed[self.stand_up_start : self.stand_up_end]
            )
        if self.sit_down_start is not None:
            self.sit_down_max_shoulder_velocity = np.nanmax(
                shoulder_speed[self.sit_down_start : self.sit_down_end]
            )

    def set_turn_phases(self, turn_mask: np.ndarray, fps: float):
        """
        Turn: the first turning segment after standing up (the 180 deg turn at the far end).
        Turn to sit: the last turning segment of the TUG (the turn before sitting down).
        With only one turning segment, only the turn is set. Call set_sit_stand_phases first.

        Args:
            turn_mask: turning mask of the whole recording
            fps: sampling rate in Hz
        """
        if self.stand_up_end is None:
            return
        turning_segments = get_segment_borders(turn_mask[self.stand_up_end : self.end])
        if not turning_segments:
            return

        self.turn_start = self.stand_up_end + turning_segments[0][0]
        self.turn_end = self.stand_up_end + turning_segments[0][1]
        self.turn_duration = (self.turn_end - self.turn_start) / fps

        if len(turning_segments) >= 2:
            self.turn_to_sit_start = self.stand_up_end + turning_segments[-1][0]
            self.turn_to_sit_end = self.stand_up_end + turning_segments[-1][1]
            self.turn_to_sit_duration = (self.turn_to_sit_end - self.turn_to_sit_start) / fps

    def set_turn_steps(self, gait_events: list[GaitEvent]):
        """
        Number of steps in the turn and the turn to sit: the initial contacts (a foot landing)
        that fall inside each phase. Call set_turn_phases first.

        Args:
            gait_events: gait events of the whole recording
        """
        initial_contact_frames = [event.frame for event in gait_events if event.type == "IC"]
        if self.turn_start is not None:
            self.turn_steps = sum(
                self.turn_start <= frame < self.turn_end for frame in initial_contact_frames
            )
        if self.turn_to_sit_start is not None:
            self.turn_to_sit_steps = sum(
                self.turn_to_sit_start <= frame < self.turn_to_sit_end
                for frame in initial_contact_frames
            )

    def set_walking_phases(self, fps: float):
        """
        Walking out: from the end of standing up to the start of the turn.
        Walking back: from the end of the turn to the start of the turn to sit (or to the start
        of sitting down, if no turn to sit was found). Call set_turn_phases first.

        Args:
            fps: sampling rate in Hz
        """
        if self.turn_start is None:
            return
        self.walk_out_start = self.stand_up_end
        self.walk_out_end = self.turn_start
        self.walk_out_duration = (self.walk_out_end - self.walk_out_start) / fps

        walk_back_end = (
            self.turn_to_sit_start if self.turn_to_sit_start is not None else self.sit_down_start
        )
        if walk_back_end is None:
            return
        self.walk_back_start = self.turn_end
        self.walk_back_end = walk_back_end
        self.walk_back_duration = (self.walk_back_end - self.walk_back_start) / fps

    def set_walking_parameters(
        self,
        gait_events: list[GaitEvent],
        gait_cycles: list[GaitCycle],
        trunk_angles: np.ndarray,
    ):
        """
        Number of steps, mean stride time, length and velocity, and max trunk angle of the
        walking out and walking back phases. Call set_walking_phases first.

        Args:
            gait_events: gait events of the whole recording
            gait_cycles: gait cycles of the whole recording, see get_gait_cycles in util
            trunk_angles: trunk angle (degrees) relative to the sitting baseline, whole recording
        """
        if self.walk_out_start is not None:
            (
                self.walk_out_steps,
                self.walk_out_stride_time,
                self.walk_out_stride_length,
                self.walk_out_stride_velocity,
            ) = get_step_and_stride_parameters(
                gait_events, gait_cycles, self.walk_out_start, self.walk_out_end
            )
            self.walk_out_max_trunk_angle = np.nanmax(
                trunk_angles[self.walk_out_start : self.walk_out_end]
            )
        if self.walk_back_start is not None:
            (
                self.walk_back_steps,
                self.walk_back_stride_time,
                self.walk_back_stride_length,
                self.walk_back_stride_velocity,
            ) = get_step_and_stride_parameters(
                gait_events, gait_cycles, self.walk_back_start, self.walk_back_end
            )
            self.walk_back_max_trunk_angle = np.nanmax(
                trunk_angles[self.walk_back_start : self.walk_back_end]
            )

    def __repr__(self):
        # short form, used when a list of TUGs is displayed
        return f"TUG(start={self.start}, end={self.end})"


MIN_SIT_STAND_DURATION = 0.75  # seconds
HIP_DOWN_THR = 0.1  # fraction (normalized)
HIP_UP_THR = 0.1  # fraction (normalized)
SHOULDER_UP_THR = 0.05
TRUNK_ANGLE_THR = (
    7.5  # degrees TODO: assuming they return to a sitting position within thr degrees of baseline
)
MIN_LEAN_TIME = 1  # sec
TURN_THR = 0.15
MIN_TURN_DURATION = 0.5  # seconds
ANKLE_THR = 0.8  # multiplier of the velocity, gives the ankle speed threshold
INITIAL_STEP_SPEED_THR = 1.0  # m/s, velocity of the first gait event detection
MAX_STRIDE_TIME = 2.0  # seconds, longer IC -> IC intervals are not gait cycles
MIN_SWING_TIME = 0.3  # seconds
MIN_STANCE_TIME = 0.3  # seconds


class TimedUpAndGoRecording:
    def __init__(self, system, keypoints, labels, fps=100):
        self.system = system
        self.keypoints = keypoints
        self.labels = labels
        self.fps = fps
        # frame where the T-pose at the start ends, see detect_t_pose_end in util
        self.t_pose_end: int | None = None
        self.sit_mask = None
        self.stand_mask = None
        self.turn_mask = None
        self.gait_events: list[GaitEvent] = []
        # ankle speed threshold of the final gait event detection (m/s):
        # ANKLE_THR * mean stride velocity of the initial gait cycles
        self.step_speed_threshold = np.nan
        self.gait_cycles: list[GaitCycle] = []
        # one TUG trial per recording, None if it could not be found
        self.tug: TimedUpAndGo | None = None

    def analyze(self):
        self.t_pose_end, _, _ = detect_t_pose_end(
            self.keypoints,
            self.labels,
            sampling_rate=self.fps,
            baseline_end=2,
        )
        self.baseline_end = int(self.t_pose_end + 1 * self.fps)  # baseline_duration in seconds
        # hips
        hip_vertical = self.keypoints[:, self.labels.index("mid_hip"), 2]
        hip_down, _ = get_keypoint_position_mask(
            hip_vertical,
            self.t_pose_end,
            "down",
            MIN_SIT_STAND_DURATION * self.fps,
            HIP_DOWN_THR,
            95,
        )
        hip_up, hip_vertical = get_keypoint_position_mask(
            hip_vertical, self.t_pose_end, "up", MIN_SIT_STAND_DURATION * self.fps, HIP_UP_THR, 95
        )
        # shoulders
        shoulder_vertical = self.keypoints[:, self.labels.index("mid_shoulder"), 2]
        shoulder_up, shoulder_vertical = get_keypoint_position_mask(
            shoulder_vertical,
            self.t_pose_end,
            "up",
            MIN_SIT_STAND_DURATION * self.fps,
            SHOULDER_UP_THR,
            95,
        )
        # tunk angles
        self.trunk_angles, upright_mask = get_trunk_angle_and_movement_mask(
            self.keypoints,
            self.labels,
            self.t_pose_end,
            TRUNK_ANGLE_THR,
            MIN_LEAN_TIME * self.fps,
        )
        # turninig
        shoulder_horizontal_velocity = np.abs(
            np.gradient(
                get_segment_vectors(
                    self.keypoints,
                    self.labels,
                    start_kpt_name="left_shoulder",
                    end_kpt_name="right_shoulder",
                )[:, 0]
            )
        )
        straight_mask, shoulder_horizontal_velocity = get_keypoint_position_mask(
            shoulder_horizontal_velocity,
            self.t_pose_end,
            "side",
            MIN_TURN_DURATION * self.fps,
            TURN_THR,
            100,
        )

        # final masks
        self.sit_mask = hip_down & upright_mask  # hips down and trunk straight
        self.stand_mask = hip_up & shoulder_up  # hips up and shoulders up
        self.turn_mask = ~straight_mask  # shoulders in line (horizontal)

        # one trial per recording: from the first sitting period (before the TUG) to the
        # start of the last one (after the TUG); shorter breaks in sitting in between are ignored
        sitting_segments = get_segment_borders(self.sit_mask)
        if len(sitting_segments) >= 2:
            self.tug = TimedUpAndGo(start=sitting_segments[0][0], end=sitting_segments[-1][0])
        self.step_speed_threshold = estimate_speed_threshold(
            self.keypoints,
            self.labels,
            fps=self.fps,
            ankle_thr=ANKLE_THR,
            initial_speed_threshold=INITIAL_STEP_SPEED_THR,
            max_stride_time=MAX_STRIDE_TIME,
            min_swing_time=MIN_SWING_TIME,
            min_stance_time=MIN_STANCE_TIME,
            event_mask=~self.turn_mask,  # walking speed from straight strides only
        )
        # no mask here: steps inside the turns are needed for the turn step counts
        self.gait_events = get_gait_events(
            self.keypoints,
            self.labels,
            fps=self.fps,
            speed_threshold=self.step_speed_threshold,
            min_swing_time=MIN_SWING_TIME,
            min_stance_time=MIN_STANCE_TIME,
        )
        # events are detected inside turns too (turn steps), so mark them for GaitCycle.valid
        for event in self.gait_events:
            event.segment = "turn" if self.turn_mask[event.frame] else "straight"
        self.gait_cycles = get_gait_cycles(
            self.gait_events, self.keypoints, self.labels, self.fps, MAX_STRIDE_TIME
        )
        if self.tug is not None:
            self.tug.set_sit_stand_phases(self.sit_mask, self.stand_mask, self.fps)
            self.tug.set_trunk_bending(self.trunk_angles, self.fps)
            self.tug.set_shoulder_velocity(self.keypoints, self.labels, self.fps)
            self.tug.set_turn_phases(self.turn_mask, self.fps)
            self.tug.set_turn_steps(self.gait_events)
            self.tug.set_walking_phases(self.fps)
            self.tug.set_walking_parameters(self.gait_events, self.gait_cycles, self.trunk_angles)

    def plot(self):
        """
        Whole recording: mid_shoulder position, trunk bending angle, trunk angular velocity,
        mid_shoulder speed and ankle speeds with the step speed threshold. A dashed
        line marks the start of the TUG; the standing up, sitting down and turning phases are
        shaded. Call analyze() first.

        Returns:
            the figure
        """
        phase_colors = {
            "stand up": "tab:green",
            "sit down": "tab:orange",
            "turn": "tab:red",
            "turn to sit": "tab:brown",
        }
        side_colors = {"left": "tab:blue", "right": "tab:olive"}

        shoulder_position = self.keypoints[:, self.labels.index("mid_shoulder"), :]
        shoulder_speed = np.linalg.norm(np.gradient(shoulder_position, axis=0), axis=1) * self.fps
        trunk_angular_velocity = np.gradient(self.trunk_angles) * self.fps

        fig, axs = plt.subplots(6, 1, figsize=(15, 12), sharex=True)
        fig.suptitle(self.system)

        axs[0].set_title("mid_shoulder position")
        axs[0].plot(shoulder_position, label=["horizontal", "depth", "vertical"])
        axs[0].set_ylabel("m")

        axs[1].set_title("trunk bending angle")
        axs[1].plot(self.trunk_angles, "tab:purple")
        axs[1].set_ylabel("deg")

        axs[2].set_title("trunk angular velocity")
        axs[2].plot(trunk_angular_velocity, "tab:purple")
        axs[2].set_ylabel("deg/s")

        axs[3].set_title("mid_shoulder speed")
        axs[3].plot(shoulder_speed, "tab:blue")
        axs[3].set_ylabel("m/s")

        # one row per ankle: left in axs[4], right in axs[5]
        ankle_legend_handles = {}
        for ankle_ax, (side, color) in zip(axs[4:], side_colors.items()):
            ankle_speed = get_ankle_speed(self.keypoints, self.labels, side, self.fps)
            ankle_ax.set_title(f"{side} ankle speed")
            ankle_ax.plot(ankle_speed, color=color, label=f"{side} ankle")
            initial_contact_frames = [
                event.frame
                for event in self.gait_events
                if event.type == "IC" and event.side == side
            ]
            ankle_ax.plot(
                initial_contact_frames,
                ankle_speed[initial_contact_frames],
                linestyle="none",
                marker="d",
                markersize=5,
                color="#940909",
                label="step (initial contact)",
            )
            ankle_ax.axhline(self.step_speed_threshold, color="#00000049", label="speed threshold")
            ankle_ax.set_ylabel("m/s")
            # only the ankle lines in these legends, the phases are already in the top ones
            ankle_legend_handles[ankle_ax] = list(ankle_ax.get_lines())
        axs[5].set_xlabel("frame")

        if self.t_pose_end is not None:
            for ax in axs:
                ax.axvline(self.t_pose_end, color="k", alpha=0.5, linestyle=":", label="T-pose end")

        tug = self.tug
        if tug is not None:
            for ax in axs:
                ax.axvline(
                    tug.start,
                    color="k",
                    linestyle="--",
                    linewidth=1,
                    label="tug start",
                )
                if tug.stand_up_start is not None:
                    ax.axvspan(
                        tug.stand_up_start,
                        tug.stand_up_end,
                        color=phase_colors["stand up"],
                        alpha=0.25,
                        label="stand up",
                    )
                if tug.sit_down_start is not None:
                    ax.axvspan(
                        tug.sit_down_start,
                        tug.sit_down_end,
                        color=phase_colors["sit down"],
                        alpha=0.25,
                        label="sit down",
                    )
                if tug.turn_start is not None:
                    ax.axvspan(
                        tug.turn_start,
                        tug.turn_end,
                        color=phase_colors["turn"],
                        alpha=0.25,
                        label="turn",
                    )
                if tug.turn_to_sit_start is not None:
                    ax.axvspan(
                        tug.turn_to_sit_start,
                        tug.turn_to_sit_end,
                        color=phase_colors["turn to sit"],
                        alpha=0.25,
                        label="turn to sit",
                    )

        axs[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        axs[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        for ankle_ax, handles in ankle_legend_handles.items():
            ankle_ax.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(1.01, 1),
                borderaxespad=0,
            )
        plt.tight_layout()
        return fig
