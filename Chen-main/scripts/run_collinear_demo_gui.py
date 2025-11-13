import sys, os, math, time
sys.path.append(os.path.join(os.getcwd(), 'safe_control-main'))
from tracking import LocalTrackingController
from utils import plotting, env as envmod
import matplotlib
# do NOT force Agg backend so GUI can open
import matplotlib.pyplot as plt
import numpy as np


def run_collinear_gui(improver_tangential_gain=0.6):
    # Robot starts at x=0, goal at x=4, obstacle centered at x=2 on the same y
    known_obs = np.array([[2.0, 0.0, 0.5]])
    if known_obs.shape[1] != 7:
        known_obs = np.hstack((known_obs, np.zeros((known_obs.shape[0], 4))))

    plot_handler = plotting.Plotting(width=6.0, height=4.0, known_obs=known_obs)
    ax, fig = plot_handler.plot_grid("")
    env_handler = envmod.Env(width=6.0, height=4.0, known_obs=known_obs)

    robot_spec = {'model':'SingleIntegrator2D','v_max':1.0,'radius':0.25, 'exploration': False}
    X0 = np.array([0.0, 0.0])
    controller = {'pos':'cbf_qp','att':'velocity_tracking_yaw'}

    ctrl = LocalTrackingController(X0, robot_spec,
                 controller_type=controller, dt=0.05,
                 show_animation=True, save_animation=False, show_mpc_traj=False,
                     enable_rotation=False, raise_error=False,
                     ax=ax, fig=fig, env=env_handler,
                     enable_action_improver=True, improver_eta=0.6,
                     improver_backup_scale=0.4, improver_strict_stop=True,
                     improver_tangential_gain=improver_tangential_gain)

    # Replace pos_controller with pass-through so only the action improver runs
    class PassThroughPosController:
        def __init__(self):
            self.status = 'optimal'
            self.cbf_param = {'alpha': 0.0}
        def solve_control_problem(self, robot_state, control_ref, obs_list):
            # return nominal control directly
            uref = control_ref.get('u_ref', None)
            if uref is not None:
                return uref
            # fallback: compute naive velocity towards goal
            goal = control_ref.get('goal', None)
            if goal is None:
                return np.zeros((2,1))
            pos = robot_state[0:2,0]
            v = (np.array(goal).reshape(2) - pos)
            if np.linalg.norm(v) > 1e-6:
                v = v / np.linalg.norm(v) * min(1.0, np.linalg.norm(v))
            return v.reshape(-1,1)

    ctrl.pos_controller = PassThroughPosController()

    # waypoints: from (0,0) to (4,0)
    wps = np.array([[0.0, 0.0], [4.0, 0.0]], dtype=float)
    ctrl.set_waypoints(wps)

    dt = ctrl.dt
    elapsed = 0.0
    max_time = 30.0
    min_dist = float('inf')

    # Step loop (do not auto-close the figure so user can inspect)
    while True:
        pos = ctrl.robot.get_position()
        dist = np.linalg.norm(pos - known_obs[0, :2]) - (known_obs[0,2] + robot_spec['radius'])
        if dist < min_dist:
            min_dist = dist
        ret = ctrl.control_step()
        elapsed += dt
        ctrl.draw_plot(pause=0.01)
        if ret == -1:
            print('Reached final waypoint after', round(elapsed, 3), 's')
            break
        if ret == -2:
            print('Stopped due to collision/infeasible at', round(elapsed,3), 's')
            break
        if elapsed >= max_time:
            print('Timeout at', round(elapsed,3), 's')
            break

    # Print summary
    print('--- Summary ---')
    print('improver_tangential_gain:', improver_tangential_gain)
    print('improver_intervened (last step):', getattr(ctrl, 'improver_intervened', False))
    print('improver_intervention_count:', getattr(ctrl, 'improver_intervene_count', 0))
    print('CBF-QP intervention count:', getattr(ctrl, 'cbf_intervene_count', 0))
    print('min_distance_to_obstacle (signed, m):', round(min_dist, 4))

    # keep the plot open for user inspection
    print('Closing: close the Matplotlib window to finish.')
    plt.show(block=True)


if __name__ == '__main__':
    run_collinear_gui(improver_tangential_gain=0.6)
