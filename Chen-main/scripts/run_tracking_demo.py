import sys, os, glob, imageio, math
import matplotlib
sys.path.append(os.path.join(os.getcwd(), 'safe_control-main'))
from tracking import LocalTrackingController
from utils import plotting, env as envmod
import matplotlib.pyplot as plt
import numpy as np

def main():
    # Ensure output dir exists
    out_dir = os.path.join(os.getcwd(), 'output', 'animations')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Build env and plotting
    # Use the original known_obs list from tracking.single_agent_main for consistency
    known_obs = np.array([[2.2, 5.0, 0.2], [3.0, 5.0, 0.2], [4.0, 9.0, 0.3], [1.5, 10.0, 0.5], [9.0, 11.0, 1.0], [7.0, 7.0, 3.0], [4.0, 3.5, 1.5],
                        [10.0, 7.3, 0.4],
                        [6.0, 13.0, 0.7], [5.0, 10.0, 0.6], [11.0, 5.0, 0.8], [13.5, 11.0, 0.6]])
    # Ensure known_obs matches the 7-column format expected by Env/Plotting
    if len(known_obs) > 0 and known_obs.shape[1] != 7:
        known_obs = np.hstack((known_obs, np.zeros((known_obs.shape[0], 4))))

    plot_handler = plotting.Plotting(width=14.0, height=14.0, known_obs=known_obs)
    ax, fig = plot_handler.plot_grid("")
    env_handler = envmod.Env(width=14.0, height=14.0, known_obs=known_obs)

    # Controller spec for SingleIntegrator2D
    robot_spec = {'model':'SingleIntegrator2D','v_max':1.0,'radius':0.25, 'exploration': False}
    X0 = np.array([2.0, 2.0])
    controller = {'pos':'cbf_qp','att':'velocity_tracking_yaw'}

    # Enable CBF-QP (pos controller) and disable the legacy action improver
    ctrl = LocalTrackingController(X0, robot_spec,
                 controller_type=controller, dt=0.05,
                 show_animation=True, save_animation=False, show_mpc_traj=False,
                     enable_rotation=True, raise_error=False,
                     ax=ax, fig=fig, env=env_handler,
                     enable_action_improver=False)

    # Use the original waypoints from tracking.single_agent_main
    wps = np.array([
        [2, 2, math.pi/2],
        [2, 12, 0],
        [12, 12, 0],
        [12, 2, 0]
    ], dtype=float)
    ctrl.set_waypoints(wps)

    # Run long enough to reach the goal so you can watch the full trajectory
    tf = 30.0
    print('Running demo for', tf, 'seconds (dt=', ctrl.dt, ')')
    # Run the controller step-by-step so we can keep the interactive window
    # open until the final waypoint is reached. We'll allow automatic
    # extension of the allowed run time by 10%% if needed.
    dt = ctrl.dt
    elapsed = 0.0
    max_allowed = tf * 5.0  # hard cap to avoid infinite runs (5x the base tf)
    current_deadline = tf
    # Remove existing CSV if present
    csv_path = os.path.join(os.getcwd(), 'output.csv')
    try:
        if os.path.exists(csv_path):
            os.remove(csv_path)
    except Exception:
        pass

    # Step loop
    # prepare CSV for per-step logging
    csv_path = os.path.join(os.getcwd(), 'output.csv')
    try:
        with open(csv_path, 'w', newline='') as _f:
            import csv as _csv
            writer = _csv.writer(_f)
            writer.writerow(['x', 'y', 'state_raw...', 'u0', 'u1', 'alpha1', 'alpha2'])
    except Exception:
        pass

    while True:
        ret = ctrl.control_step()
        ctrl.draw_plot()
        # append per-step log
        try:
            robot_state = ctrl.robot.X[:,0].flatten()
            control_input = np.array(ctrl.get_control_input()).flatten()
            try:
                alpha1 = ctrl.pos_controller.cbf_param.get('alpha1', None)
                alpha2 = ctrl.pos_controller.cbf_param.get('alpha2', None)
                if alpha1 is None and 'alpha' in ctrl.pos_controller.cbf_param:
                    alpha1 = ctrl.pos_controller.cbf_param.get('alpha', 0.0)
                if alpha2 is None and 'alpha' in ctrl.pos_controller.cbf_param:
                    alpha2 = ctrl.pos_controller.cbf_param.get('alpha', 0.0)
            except Exception:
                alpha1 = 0.0
                alpha2 = 0.0
            import csv as _csv
            with open(csv_path, 'a', newline='') as _f:
                writer = _csv.writer(_f)
                row = list(robot_state[:2]) + list(robot_state[2:]) + list(control_input) + [alpha1, alpha2]
                writer.writerow(row)
        except Exception:
            pass
        elapsed += dt
        # If reached goal, control_step returns -1
        if ret == -1:
            print('Reached final waypoint after', round(elapsed, 2), 'seconds')
            break
        # If infeasible or collision, break to avoid infinite loop
        if ret == -2:
            print('Stopped due to collision or infeasible QP at elapsed=', round(elapsed, 2))
            break
        # If we've passed the current deadline, extend by 10%% if still within hard cap
        if elapsed >= current_deadline:
            if current_deadline * 1.1 <= max_allowed:
                current_deadline *= 1.1
                print('Extending deadline by 10%% to', round(current_deadline, 2), 'seconds')
            else:
                print('Reached maximum allowed run time, stopping at', round(elapsed, 2), 'seconds')
                break

    # Note: save_animation is False so no PNGs are written. Use the GUI to inspect the trajectory.
    # The controller wrote `output.csv` with per-step states; plot it now so the full path can be inspected.
    csv_path = os.path.join(os.getcwd(), 'output.csv')
    if os.path.exists(csv_path):
        import csv as _csv
        xs = []
        ys = []
        with open(csv_path, 'r', newline='') as f:
            reader = _csv.reader(f)
            headers = next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    try:
                        x = float(row[0])
                        y = float(row[1])
                    except Exception:
                        continue
                    xs.append(x)
                    ys.append(y)

        # Plot final trajectory on a fresh figure with obstacles and waypoints
        ax2, fig2 = plot_handler.plot_grid('Final trajectory')
        ax2.plot(xs, ys, '-b', linewidth=2, label='trajectory')
        # plot waypoints
        wpx = [w[0] for w in wps]
        wpy = [w[1] for w in wps]
        ax2.plot(wpx, wpy, 'ro-', label='waypoints')
        ax2.legend()
        plt.show(block=True)
    else:
        print('No output.csv found; cannot plot full trajectory')

    # Print intervention summary
    print('improver_intervened flag (last step):', getattr(ctrl, 'improver_intervened', False))
    print('improver intervention count:', getattr(ctrl, 'improver_intervene_count', 0))
    print('CBF-QP intervention count:', getattr(ctrl, 'cbf_intervene_count', 0))
    try:
        print('last_u_ref:', np.array(ctrl.last_u_ref).reshape(-1))
        print('last_u_qp :', np.array(ctrl.last_u_qp).reshape(-1))
        print('last_u_final :', np.array(ctrl.last_u_final).reshape(-1))
    except Exception:
        pass

if __name__ == '__main__':
    main()
