"""THỰC NGHIỆM: 3 gamma × 3 bản đồ seed × 4 policy.

Chạy: python run_experiments.py
Đổi số episode: python run_experiments.py --episodes 1500
Không cần Streamlit để chạy thử nghiệm. Dữ liệu lưu trong results/.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use('Agg')  # Lưu ảnh khi không có giao diện đồ họa.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from treasure_gridworld.world import generate_world, ACTION_NAMES
from treasure_gridworld.agents import value_iteration, q_learning, manhattan_greedy_policy, random_policy
from treasure_gridworld.evaluate import evaluate
from treasure_gridworld.game_ui import draw_board
from treasure_gridworld.visualization import draw_values

# Cấu hình batch gốc: khác preset demo TEST_01 (phạt bẫy -50).
WORLD = dict(size=6, wall_density=.10, trap_count=3, success_probability=.8,
             step_reward=-.04, treasure_reward=10., trap_reward=-10.)
ALPHA, EPSILON, MAX_STEPS = .2, .25, 150


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run(args):
    seeds = [int(s) for s in args.seeds.split(',')]
    gammas = [float(g) for g in args.gammas.split(',')]
    if len(set(gammas)) < 3 or any(not 0 <= g < 1 for g in gammas):
        raise ValueError('Cần ít nhất 3 gamma khác nhau trong [0,1).')
    if len(set(seeds)) != len(seeds) or len(set(gammas)) != len(gammas):
        raise ValueError('Không lặp lại seed hoặc gamma.')
    if args.episodes < 500 or args.eval_episodes < 1:
        raise ValueError('Cần ít nhất 500 episode huấn luyện và 1 lượt đánh giá.')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, curves, residuals, stability_rows = [], [], [], []
    seed_manifest = {}

    for gamma in gammas:
        for seed in seeds:
            # Bước 1: cùng map seed -> cùng môi trường ở mọi gamma.
            world = generate_world(seed=seed, **WORLD)
            training_seed = 1000 + seed
            random_seed = 5000 + seed
            eval_seeds = [100000 + seed*1000+i for i in range(args.eval_episodes)]
            seed_manifest[str(seed)] = {'training': training_seed, 'random_policy': random_seed,
                                        'evaluation': eval_seeds}

            # Bước 2: tính hoặc học policy độc lập với seed đánh giá.
            vi = value_iteration(world, gamma=gamma)
            ql = q_learning(world, alpha=ALPHA, gamma=gamma, epsilon=EPSILON,
                            episodes=args.episodes, max_steps=MAX_STEPS, seed=training_seed)
            policies = {'Value Iteration': vi.policy, 'Q-Learning': ql.policy,
                        'Greedy baseline': manhattan_greedy_policy(world),
                        'Random baseline': random_policy(world, seed=random_seed)}
            # Bước 3: cùng danh sách seed đánh giá và giới hạn bước cho 4 policy.
            for method, policy in policies.items():
                last = (vi.policy_stability[-1][1] if method == 'Value Iteration' else
                        ql.policy_stability[-1][1] if method == 'Q-Learning' and ql.policy_stability else None)
                rows.append(dict(map_seed=seed, gamma=gamma, method=method,
                                 policy_stability_final=last,
                                 train_episodes=args.episodes if method == 'Q-Learning' else 0,
                                 vi_iterations=len(vi.residuals) if method == 'Value Iteration' else 0,
                                 vi_converged=vi.converged if method == 'Value Iteration' else None,
                                 evaluation_episodes=args.eval_episodes,
                                 **evaluate(world, policy, eval_seeds, gamma, MAX_STEPS)))
            # Bước 4: ghi dữ liệu từng episode và từng vòng lặp (không tạo số giả).
            for i, (reward, success, steps) in enumerate(zip(ql.episode_returns, ql.episode_success, ql.episode_steps), 1):
                curves.append(dict(map_seed=seed, gamma=gamma, episode=i, training_return=reward,
                                   training_success=success, training_steps=steps, epsilon=ql.epsilon_history[i-1]))
            for i, residual in enumerate(vi.residuals, 1):
                residuals.append(dict(map_seed=seed, gamma=gamma, iteration=i, bellman_residual=residual,
                                      policy_stability=vi.policy_stability[i-1][1]))
            for ep, fraction in ql.policy_stability:
                stability_rows.append(dict(map_seed=seed, gamma=gamma, episode=ep, policy_stability=fraction))
            print(f'gamma={gamma}, map_seed={seed}, VI={len(vi.residuals)} iterations, QL={args.episodes} episodes', flush=True)

    # Bước 5: tổng hợp trung bình theo gamma và thuật toán, qua các map seed.
    raw = pd.DataFrame(rows)
    curve = pd.DataFrame(curves)
    residual = pd.DataFrame(residuals)
    stability = pd.DataFrame(stability_rows)
    summary = raw.groupby(['gamma', 'method'], as_index=False).agg(
        mean_return=('mean_return', 'mean'), std_across_maps=('mean_return', 'std'),
        success_rate=('success_rate', 'mean'), success_rate_std_across_maps=('success_rate', 'std'),
        trap_rate=('trap_rate', 'mean'), timeout_rate=('timeout_rate', 'mean'),
        mean_steps=('mean_steps', 'mean'), mean_discounted_return=('mean_discounted_return', 'mean'),
        final_policy_stability=('policy_stability_final', 'mean'))
    for name, frame in [('raw_results.csv', raw), ('summary.csv', summary),
                        ('q_learning_curve.csv', curve), ('vi_residuals.csv', residual),
                        ('q_learning_stability.csv', stability)]:
        frame.to_csv(output/name, index=False, encoding='utf-8-sig')

    # Manifest ghi đủ thông số để người khác chạy lại chính xác thử nghiệm.
    manifest = dict(environment=WORLD, map_seeds=seeds, gammas=gammas,
                    training=dict(alpha=ALPHA, epsilon_initial=EPSILON, epsilon_decay=True,
                                  epsilon_decay_factor=.996, epsilon_floor='min(.02,epsilon)',
                                  episodes=args.episodes, max_steps=MAX_STEPS),
                    evaluation_episodes_per_policy=args.eval_episodes, seeds_by_map=seed_manifest,
                    stability_definition={'VI': 'consecutive iterations', 'QL': '50-episode checkpoints (and last episode)'},
                    versions={'python': platform.python_version(), 'numpy': np.__version__,
                              'pandas': pd.__version__, 'matplotlib': matplotlib.__version__}, command_argv=sys.argv)
    (output/'experiment_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

    # Bước 6: xuất hình minh chứng từ dữ liệu vừa chạy.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, part in summary.groupby('method'):
        ax.plot(part.gamma, part.success_rate*100, marker='o', label=method)
    ax.set(xlabel='Gamma', ylabel='Success rate (%)', ylim=(-2, 102), title='Success rate across map seeds')
    ax.legend(); ax.grid(alpha=.2)
    save_plot(fig, output/'success_by_gamma.png')

    curve['ma50'] = curve.groupby(['gamma','map_seed'])['training_return'].transform(lambda x: x.rolling(50, min_periods=1).mean())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for gamma, part in curve.groupby('gamma'):
        avg = part.groupby('episode')['ma50'].mean()
        ax.plot(avg.index, avg.values, label=f'gamma={gamma}')
    ax.set(xlabel='Episode', ylabel='Moving average return (50 episodes)', title='Q-Learning training')
    ax.legend(); ax.grid(alpha=.2)
    save_plot(fig, output/'q_learning_convergence.png')

    # Ảnh và ví dụ transition cho bản đồ đầu tiên trong batch.
    world = generate_world(seed=seeds[0], **WORLD)
    vi = value_iteration(world, gamma=gammas[0])
    save_plot(draw_board(world, world.start, [world.start]), output/'sample_gridworld.png')
    save_plot(draw_values(world, vi.values, vi.policy), output/'sample_value_policy.png')
    transitions = []
    for state in [s for s in world.states if not world.is_terminal(s)][:5]:
        for action in range(4):
            for o in world.transitions(state, action):
                transitions.append({'state': str(state), 'action': ACTION_NAMES[action],
                                    'next_state': str(o.next_state), 'probability': o.probability,
                                    'reward': o.reward, 'terminal': o.terminated})
    pd.DataFrame(transitions).to_csv(output/'transition_examples.csv', index=False, encoding='utf-8-sig')
    print('\nSUMMARY\n', summary.round(4).to_string(index=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--eval-episodes', type=int, default=60)
    parser.add_argument('--seeds', default='11,22,33')
    parser.add_argument('--gammas', default='0.50,0.80,0.95')
    parser.add_argument('--output', default='results')
    run(parser.parse_args())
