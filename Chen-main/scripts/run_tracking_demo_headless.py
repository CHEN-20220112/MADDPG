import sys, os, glob, math, time
sys.path.append(os.path.join(os.getcwd(), 'safe_control-main'))
from tracking import LocalTrackingController
from utils import plotting, env as envmod
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    # Use same known_obs and waypoints as interactive demo, but run headless
    known_obs = np.array([[2.2, 5.0, 0.2], [3.0, 5.0, 0.2], [4.0, 9.0, 0.3], [1.5, 10.0, 0.5], [9.0, 11.0, 1.0], [7.0, 7.0, 3.0], [4.0, 3.5, 1.5],
                        [10.0, 7.3, 0.4],
                        [6.0, 13.0, 0.7], [5.0, 10.0, 0.6], [11.0, 5.0, 0.8], [13.5, 11.0, 0.6]])
    if len(known_obs) > 0 and known_obs.shape[1] != 7:
        known_obs = np.hstack((known_obs, np.zeros((known_obs.shape[0], 4))))

    plot_handler = plotting.Plotting(width=14.0, height=14.0, known_obs=known_obs)
    # Create a non-interactive figure/axis so tracking controller has placeholders
    fig, ax = plt.subplots()
    env_handler = envmod.Env(width=14.0, height=14.0, known_obs=known_obs)

    robot_spec = {'model':'SingleIntegrator2D','v_max':1.0,'radius':0.25, 'exploration': False}
    X0 = np.array([2.0, 2.0])
    controller = {'pos':'cbf_qp','att':'velocity_tracking_yaw'}

    # Enable CBF-QP and disable legacy action improver
    ctrl = LocalTrackingController(X0, robot_spec,
                 controller_type=controller, dt=0.05,
                 show_animation=False, save_animation=False, show_mpc_traj=False,
                     enable_rotation=True, raise_error=False,
                     ax=ax, fig=fig, env=env_handler,
                     enable_action_improver=False)

    wps = np.array([
        [2, 2, math.pi/2],
        [2, 12, 0],
        [12, 12, 0],
        [12, 2, 0]
    ], dtype=float)
    ctrl.set_waypoints(wps)

    tf = 30.0
    dt = ctrl.dt
    elapsed = 0.0
    max_allowed = tf * 5.0
    current_deadline = tf

    # Step loop
    while True:
        ret = ctrl.control_step()
        elapsed += dt
        if ret == -1:
            print('Reached final waypoint after', round(elapsed, 2), 'seconds')
            break
        if ret == -2:
            print('Stopped due to collision or infeasible QP at elapsed=', round(elapsed, 2))
            break
        if elapsed >= current_deadline:
            if current_deadline * 1.1 <= max_allowed:
                current_deadline *= 1.1
                print('Extending deadline by 10% to', round(current_deadline, 2), 'seconds')
            else:
                print('Reached maximum allowed run time, stopping at', round(elapsed, 2), 'seconds')
                break

    # Print summary
    print('--- Intervention summary ---')
    print('improver_intervened (last step):', getattr(ctrl, 'improver_intervened', False))
    print('improver_intervention_count:', getattr(ctrl, 'improver_intervene_count', 0))
    print('CBF-QP intervention count:', getattr(ctrl, 'cbf_intervene_count', 0))
    try:
        print('last_u_ref:', np.array(ctrl.last_u_ref).reshape(-1))
        print('last_u_qp :', np.array(ctrl.last_u_qp).reshape(-1))
        print('last_u_final :', np.array(ctrl.last_u_final).reshape(-1))
    except Exception:
        pass


if __name__ == '__main__':
    main()
