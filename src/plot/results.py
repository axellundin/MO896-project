from util.logger import Logger
from ml.replay_buffer import ReplayBuffer
import matplotlib.pyplot as plt
import numpy as np
from settings import * 

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    }
)

def compare_cartpole():

    # PPO 
    method = "ppo"
    domain = "cartpole"
    task = "swingup"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    # SAC
    method = "sac"
    domain = "cartpole"
    task = "swingup"
    log_filename_sac = f"{method}_{domain}_{task}_latest.npz"
    logger_sac = Logger(log_filename_sac)

    reward_ppo = np.array([(ts, r) for ts, r in zip(logger_ppo.time_steps, logger_ppo.rewards)])
    std_ppo = np.array([(ts, std) for ts, std in zip(logger_ppo.time_steps, logger_ppo.reward_stds)])
    reward_sac = np.array([(ts, r) for ts, r in zip(logger_sac.time_steps, logger_sac.rewards)])
    std_sac = np.array([(ts, std) for ts, std in zip(logger_sac.time_steps, logger_sac.reward_stds)])

    x_ppo = reward_ppo[:, 0] / 10
    y_ppo = reward_ppo[:, 1]
    s_ppo = std_ppo[:, 1]

    x_sac = reward_sac[:, 0]
    y_sac = reward_sac[:, 1]
    s_sac = std_sac[:, 1]

    (line_ppo,) = plt.plot(x_ppo, y_ppo, label="PPO")
    plt.fill_between(
        x_ppo,
        y_ppo - s_ppo,
        y_ppo + s_ppo,
        color=line_ppo.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    (line_sac,) = plt.plot(x_sac, y_sac, label="SAC")
    plt.fill_between(
        x_sac,
        y_sac - s_sac,
        y_sac + s_sac,
        color=line_sac.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    plt.xlabel("Samples")
    plt.ylabel("Average Reward")

    plt.legend()
    plt.tight_layout()
    fig_filename = f"{domain}_compare_reward.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)

def compare_cheetah():

    # PPO 
    method = "ppo"
    domain = "cheetah"
    task = "run"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    # SAC
    method = "sac"
    domain = "cheetah"
    task = "run"
    log_filename_sac = f"{method}_{domain}_{task}_latest.npz"
    logger_sac = Logger(log_filename_sac)

    reward_ppo = np.array([(ts, r) for ts, r in zip(logger_ppo.time_steps, logger_ppo.rewards)])
    std_ppo = np.array([(ts, std) for ts, std in zip(logger_ppo.time_steps, logger_ppo.reward_stds)])
    reward_sac = np.array([(ts, r) for ts, r in zip(logger_sac.time_steps, logger_sac.rewards)])
    std_sac = np.array([(ts, std) for ts, std in zip(logger_sac.time_steps, logger_sac.reward_stds)])

    x_ppo = reward_ppo[:, 0] / 10
    y_ppo = reward_ppo[:, 1]
    s_ppo = std_ppo[:, 1]

    x_sac = reward_sac[:, 0]
    y_sac = reward_sac[:, 1]
    s_sac = std_sac[:, 1]

    (line_ppo,) = plt.plot(x_ppo, y_ppo, label="PPO")
    plt.fill_between(
        x_ppo,
        y_ppo - s_ppo,
        y_ppo + s_ppo,
        color=line_ppo.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    (line_sac,) = plt.plot(x_sac, y_sac, label="SAC")
    plt.fill_between(
        x_sac,
        y_sac - s_sac,
        y_sac + s_sac,
        color=line_sac.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    plt.xlabel("Samples")
    plt.ylabel("Average Reward")

    plt.legend()
    plt.tight_layout()
    fig_filename = f"{domain}_compare_reward.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)

def compare_hopper():

    # PPO 
    method = "ppo"
    domain = "hopper"
    task = "stand"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    # SAC
    method = "sac"
    domain = "hopper"
    task = "stand"
    log_filename_sac = f"{method}_{domain}_{task}_latest.npz"
    logger_sac = Logger(log_filename_sac)

    reward_ppo = np.array([(ts, r) for ts, r in zip(logger_ppo.time_steps, logger_ppo.rewards)])
    std_ppo = np.array([(ts, std) for ts, std in zip(logger_ppo.time_steps, logger_ppo.reward_stds)])
    reward_sac = np.array([(ts, r) for ts, r in zip(logger_sac.time_steps, logger_sac.rewards)])
    std_sac = np.array([(ts, std) for ts, std in zip(logger_sac.time_steps, logger_sac.reward_stds)])

    x_ppo = reward_ppo[:, 0] / 10
    y_ppo = reward_ppo[:, 1]
    s_ppo = std_ppo[:, 1]

    x_sac = reward_sac[:, 0]
    y_sac = reward_sac[:, 1]
    s_sac = std_sac[:, 1]

    (line_ppo,) = plt.plot(x_ppo, y_ppo, label="PPO")
    plt.fill_between(
        x_ppo,
        y_ppo - s_ppo,
        y_ppo + s_ppo,
        color=line_ppo.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    (line_sac,) = plt.plot(x_sac, y_sac, label="SAC")
    plt.fill_between(
        x_sac,
        y_sac - s_sac,
        y_sac + s_sac,
        color=line_sac.get_color(),
        alpha=0.2,
        linewidth=0,
    )

    plt.xlabel("Samples")
    plt.ylabel("Average Reward")

    plt.legend()
    plt.tight_layout()
    fig_filename = f"{domain}_compare_reward.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)
    plt.show()

def replay_buffer_cartpole():
    domain = "cartpole"
    task = "swingup"
    buf_filename = f"sac_er_{domain}_{task}_latest.npz"
    buffer = ReplayBuffer(1, 1, 1)
    buffer.load(buf_filename)   

    max_i = buffer.size if buffer.full else buffer.ptr
    r = buffer.r[:max_i].reshape(-1)

    # r = np.clip(r, 0.0, 1.0)

    plt.figure()
    plt.hist(r, bins=50, range=(0.0, 1.0), color="C0", alpha=0.85)
    plt.xlabel("Reward")
    plt.ylabel("Count")
    plt.tight_layout()
    fig_filename = f"ER_{domain}.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)

def replay_buffer_cheetah():
    domain = "cheetah"
    task = "run"
    buf_filename = f"sac_er_{domain}_{task}_latest.npz"
    buffer = ReplayBuffer(1, 1, 1)
    buffer.load(buf_filename)   

    max_i = buffer.size if buffer.full else buffer.ptr
    r = buffer.r[:max_i].reshape(-1)

    # r = np.clip(r, 0.0, 1.0)

    plt.figure()
    plt.hist(r, bins=50, range=(0.0, 1.0), color="C0", alpha=0.85)
    plt.xlabel("Reward")
    plt.ylabel("Count")
    plt.tight_layout()
    fig_filename = f"ER_{domain}.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)

def replay_buffer_hopper():
    domain = "hopper"
    task = "stand"
    buf_filename = f"sac_er_{domain}_{task}_latest.npz"
    buffer = ReplayBuffer(1, 1, 1)
    buffer.load(buf_filename)   

    max_i = buffer.size if buffer.full else buffer.ptr
    r = buffer.r[:max_i].reshape(-1)

    # r = np.clip(r, 0.0, 1.0)

    plt.figure()
    plt.hist(r, bins=50, range=(0.0, 1.0), color="C0", alpha=0.85)
    plt.xlabel("Reward")
    plt.ylabel("Count")
    plt.tight_layout()
    fig_filename = f"ER_{domain}.pdf"
    fig_path = os.path.join(figs_dir, fig_filename)
    plt.savefig(fig_path)

def training_times():
    # CARTPOLE
    method = "ppo"
    domain = "cartpole"
    task = "swingup"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")

    method = "sac"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")
    
    # CHEETAH
    method = "ppo"
    domain = "cheetah"
    task = "run"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")

    method = "sac"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")
    
    # HOPPER
    method = "ppo"
    domain = "hopper"
    task = "stand"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")

    method = "sac"
    log_filename_ppo = f"{method}_{domain}_{task}_latest.npz"
    logger_ppo = Logger(log_filename_ppo)

    episodes = logger_ppo.episode_numbers
    times = logger_ppo.episode_wall_times

    print(f"{method}\t{domain}\t{episodes[-1]}\t{sum(times) / 3600}")

if __name__=='__main__':
    # compare_cartpole()
    # plt.cla()
    # compare_cheetah()
    # plt.cla()
    compare_hopper()
    plt.cla()
    # replay_buffer_cartpole()
    # plt.cla()
    # replay_buffer_cheetah()
    # plt.cla()
    replay_buffer_hopper()
    plt.cla()
    training_times()

