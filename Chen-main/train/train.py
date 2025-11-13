"""
# @Time    : 2021/6/30 10:07 下午
# @Author  : hezhiqiang
# @Email   : tinyzqh@163.com
# @File    : train.py
"""

# !/usr/bin/env python
import sys
import os
import socket
import setproctitle
import numpy as np
from pathlib import Path
import torch

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.getcwd(), "."))

# Append the parent directory to sys.path, otherwise the following import will fail
sys.path.append(parent_dir)

from config import get_config
from envs.env_wrappers import DummyVecEnv

"""Train script for MPEs."""


def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            # 根据参数选择环境包装器：battlefield 或示例连续/离散环境
            # Select env wrapper based on args: battlefield or example continuous/discrete env
            use_battlefield = (
                str(getattr(all_args, "env_name", "")).lower() in ["battlefield", "battlefield_v0", "bf"]
                or str(getattr(all_args, "scenario_name", "")).lower() == "battlefield_v0"
            )

            if use_battlefield:
                from envs.env_battlefield import BattlefieldParallelEnv
                # Configure safety filter via env vars so parallel workers inherit
                if getattr(all_args, "bf_enable_cbf_qp", False):
                    os.environ["BF_ENABLE_CBF_QP"] = "1"
                    # When CBF-QP is enabled, disable improver to avoid double filtering
                    os.environ["BF_ACTION_IMPROVER"] = "0"
                if getattr(all_args, "bf_disable_improver", False):
                    os.environ["BF_ACTION_IMPROVER"] = "0"
                if hasattr(all_args, "bf_cbf_alpha"):
                    os.environ["BF_CBF_ALPHA"] = str(float(all_args.bf_cbf_alpha))
                if hasattr(all_args, "bf_cbf_margin_scale"):
                    os.environ["BF_CBF_MARGIN_SCALE"] = str(float(all_args.bf_cbf_margin_scale))

                # Ensure battlefield env allows red-agent respawn during training
                env = BattlefieldParallelEnv(enable_respawn=True)
            else:
                # 默认使用连续动作示例环境；如需离散动作，可切换到 DiscreteActionEnv
                from envs.env_continuous import ContinuousActionEnv

                env = ContinuousActionEnv()
                # from envs.env_discrete import DiscreteActionEnv
                # env = DiscreteActionEnv()

            env.seed(all_args.seed + rank * 1000)
            return env

        return init_env

    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            use_battlefield = (
                str(getattr(all_args, "env_name", "")).lower() in ["battlefield", "battlefield_v0", "bf"]
                or str(getattr(all_args, "scenario_name", "")).lower() == "battlefield_v0"
            )

            if use_battlefield:
                from envs.env_battlefield import BattlefieldParallelEnv
                # Mirror safety settings for evaluation
                if getattr(all_args, "bf_enable_cbf_qp", False):
                    os.environ["BF_ENABLE_CBF_QP"] = "1"
                    os.environ["BF_ACTION_IMPROVER"] = "0"
                if getattr(all_args, "bf_disable_improver", False):
                    os.environ["BF_ACTION_IMPROVER"] = "0"
                if hasattr(all_args, "bf_cbf_alpha"):
                    os.environ["BF_CBF_ALPHA"] = str(float(all_args.bf_cbf_alpha))
                if hasattr(all_args, "bf_cbf_margin_scale"):
                    os.environ["BF_CBF_MARGIN_SCALE"] = str(float(all_args.bf_cbf_margin_scale))

                # Ensure battlefield env allows red-agent respawn during evaluation
                env = BattlefieldParallelEnv(enable_respawn=True)
            else:
                from envs.env_continuous import ContinuousActionEnv
                env = ContinuousActionEnv()
                # from envs.env_discrete import DiscreteActionEnv
                # env = DiscreteActionEnv()
            env.seed(all_args.seed + rank * 1000)
            return env

        return init_env

    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def parse_args(args, parser):
    parser.add_argument("--scenario_name", type=str, default="MyEnv", help="Which scenario to run on")
    parser.add_argument("--num_landmarks", type=int, default=3)
    parser.add_argument("--num_agents", type=int, default=2, help="number of players")

    all_args = parser.parse_known_args(args)[0]

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.algorithm_name == "rmappo":
        assert all_args.use_recurrent_policy or all_args.use_naive_recurrent_policy, "check recurrent policy!"
    elif all_args.algorithm_name == "mappo":
        assert (
            all_args.use_recurrent_policy == False and all_args.use_naive_recurrent_policy == False
        ), "check recurrent policy!"
    else:
        raise NotImplementedError

    assert (
        all_args.share_policy == True and all_args.scenario_name == "simple_speaker_listener"
    ) == False, "The simple_speaker_listener scenario can not use shared policy. Please check the config.py."

    # cuda
    suppress_verbose = bool(getattr(all_args, "use_lagrangian_cost", False))
    if all_args.cuda and torch.cuda.is_available():
        if not suppress_verbose:
            print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        if not suppress_verbose:
            print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    # run dir
    run_dir = (
        Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0] + "/results")
        / all_args.env_name
        / all_args.scenario_name
        / all_args.algorithm_name
        / all_args.experiment_name
    )
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    if not run_dir.exists():
        curr_run = "run1"
    else:
        exst_run_nums = [
            int(str(folder.name).split("run")[1])
            for folder in run_dir.iterdir()
            if str(folder.name).startswith("run")
        ]
        if len(exst_run_nums) == 0:
            curr_run = "run1"
        else:
            curr_run = "run%i" % (max(exst_run_nums) + 1)
    run_dir = run_dir / curr_run
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    setproctitle.setproctitle(
        str(all_args.algorithm_name)
        + "-"
        + str(all_args.env_name)
        + "-"
        + str(all_args.experiment_name)
        + "@"
        + str(all_args.user_name)
    )

    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    # 以真实环境的智能体数量为准，避免手动传参不一致
    try:
        num_agents = envs.envs[0].num_agent
    except Exception:
        num_agents = all_args.num_agents

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
    }

    # run experiments
    if all_args.share_policy:
        from runner.shared.env_runner import EnvRunner as Runner
    else:
        from runner.separated.env_runner import EnvRunner as Runner

    runner = Runner(config)
    runner.run()

    # post process
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    runner.writter.export_scalars_to_json(str(runner.log_dir + "/summary.json"))
    runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])
