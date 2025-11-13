from battlefield_env import env
from pettingzoo.test import parallel_api_test

def test_environment():
    """测试环境是否符合PettingZoo的Parallel API规范"""
    # 这里将变量名从 env 改为 environment，避免与导入的 env 冲突
    # Keep respawn disabled for API conformance tests (adding agents mid-episode may violate the test)
    environment = env(enable_respawn=False)
    # 运行API兼容性测试，循环1000次
    parallel_api_test(environment, num_cycles=1000)
    print("环境API测试通过！")

def run_demo():
    """运行环境演示，可视化智能体交互过程"""
    # 创建带可视化的环境
    # For demo we enable respawn so red agents will re-appear after being removed
    environment = env(render_mode="human", enable_respawn=True)
    # 重置环境，获取初始观察值
    observations, infos = environment.reset(seed=42)
    
    steps = 0
    max_steps = 200  # 限制最大步数，避免无限循环
    
    while environment.agents and steps < max_steps:
        # 为每个智能体生成随机动作（实际应用中可替换为策略模型）
        actions = {
            agent: environment.action_space(agent).sample() 
            for agent in environment.agents
        }
        
        # 执行一步环境
        observations, rewards, terminations, truncations, infos = environment.step(actions)
        steps += 1
    
    # 关闭环境
    environment.close()
    print(f"演示结束，共运行了 {steps} 步")

if __name__ == "__main__":
    # 先运行API测试，再运行演示
    test_environment()
    run_demo()
    