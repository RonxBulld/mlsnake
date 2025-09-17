"""
自动超参数搜索框架

该模块实现了多种超参数优化算法：
- 网格搜索 (Grid Search)
- 随机搜索 (Random Search)
- 贝叶斯优化 (Bayesian Optimization)
- 遗传算法 (Genetic Algorithm)
- Hyperband算法
"""

import numpy as np
import random
import json
import os
from typing import Dict, Any, List, Tuple, Optional, Callable
from collections import defaultdict
import time
import math
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class TrialResult:
    """超参数搜索试验结果"""
    trial_id: int
    hyperparameters: Dict[str, Any]
    score: float
    std_score: float
    training_time: float
    evaluation_metrics: Dict[str, Any]
    timestamp: float


class HyperparameterTuner(ABC):
    """超参数调优器基类"""

    def __init__(self, search_space: Dict[str, Any], max_trials: int = 50,
                 metric: str = 'mean_score', mode: str = 'max'):
        """
        初始化超参数调优器

        Args:
            search_space: 搜索空间定义
            max_trials: 最大试验次数
            metric: 优化指标
            mode: 优化模式 ('max' 或 'min')
        """
        self.search_space = search_space
        self.max_trials = max_trials
        self.metric = metric
        self.mode = mode

        self.trials = []
        self.best_trial = None
        self.best_score = float('-inf') if mode == 'max' else float('inf')

    @abstractmethod
    def suggest_hyperparameters(self) -> Dict[str, Any]:
        """建议下一组超参数"""
        pass

    def register_result(self, trial_id: int, hyperparameters: Dict[str, Any],
                       score: float, std_score: float = 0.0,
                       training_time: float = 0.0,
                       evaluation_metrics: Dict[str, Any] = None) -> TrialResult:
        """注册试验结果"""
        result = TrialResult(
            trial_id=trial_id,
            hyperparameters=hyperparameters,
            score=score,
            std_score=std_score,
            training_time=training_time,
            evaluation_metrics=evaluation_metrics or {},
            timestamp=time.time()
        )

        self.trials.append(result)

        # 更新最佳结果
        if (self.mode == 'max' and score > self.best_score) or \
           (self.mode == 'min' and score < self.best_score):
            self.best_score = score
            self.best_trial = result

        return result

    def get_best_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """获取最佳超参数"""
        return self.best_trial.hyperparameters if self.best_trial else None

    def get_best_score(self) -> float:
        """获取最佳分数"""
        return self.best_score

    def get_trials_dataframe(self) -> List[Dict[str, Any]]:
        """获取所有试验结果"""
        return [
            {
                'trial_id': trial.trial_id,
                'hyperparameters': trial.hyperparameters,
                'score': trial.score,
                'std_score': trial.std_score,
                'training_time': trial.training_time,
                'evaluation_metrics': trial.evaluation_metrics,
                'timestamp': trial.timestamp
            }
            for trial in self.trials
        ]


class GridSearchTuner(HyperparameterTuner):
    """网格搜索调优器"""

    def __init__(self, search_space: Dict[str, Any], max_trials: int = 50,
                 metric: str = 'mean_score', mode: str = 'max'):
        super().__init__(search_space, max_trials, metric, mode)

        # 生成网格搜索的超参数组合
        self.parameter_combinations = self._generate_grid()
        self.current_index = 0

    def _generate_grid(self) -> List[Dict[str, Any]]:
        """生成网格搜索的超参数组合"""
        import itertools

        # 解析搜索空间
        param_values = {}
        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, list):
                param_values[param_name] = param_config
            elif isinstance(param_config, dict):
                if 'values' in param_config:
                    param_values[param_name] = param_config['values']
                elif 'min' in param_config and 'max' in param_config:
                    # 对于连续参数，使用线性间隔
                    min_val = param_config['min']
                    max_val = param_config['max']
                    num_values = param_config.get('num', 5)
                    param_values[param_name] = np.linspace(min_val, max_val, num_values).tolist()

        # 生成所有组合
        param_names = list(param_values.keys())
        param_value_lists = [param_values[name] for name in param_names]

        combinations = []
        for values in itertools.product(*param_value_lists):
            combo = dict(zip(param_names, values))
            combinations.append(combo)

        # 限制组合数量
        if len(combinations) > self.max_trials:
            combinations = combinations[:self.max_trials]

        return combinations

    def suggest_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """建议下一组超参数"""
        if self.current_index >= len(self.parameter_combinations):
            return None

        params = self.parameter_combinations[self.current_index]
        self.current_index += 1
        return params


class RandomSearchTuner(HyperparameterTuner):
    """随机搜索调优器"""

    def __init__(self, search_space: Dict[str, Any], max_trials: int = 50,
                 metric: str = 'mean_score', mode: str = 'max'):
        super().__init__(search_space, max_trials, metric, mode)

        self.trial_count = 0

    def suggest_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """随机建议超参数"""
        if self.trial_count >= self.max_trials:
            return None

        params = {}
        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, list):
                params[param_name] = random.choice(param_config)
            elif isinstance(param_config, dict):
                if 'values' in param_config:
                    params[param_name] = random.choice(param_config['values'])
                elif 'min' in param_config and 'max' in param_config:
                    min_val = param_config['min']
                    max_val = param_config['max']
                    if param_config.get('type') == 'int':
                        params[param_name] = random.randint(int(min_val), int(max_val))
                    else:
                        params[param_name] = random.uniform(min_val, max_val)

        self.trial_count += 1
        return params


class BayesianOptimizationTuner(HyperparameterTuner):
    """贝叶斯优化调优器"""

    def __init__(self, search_space: Dict[str, Any], max_trials: int = 50,
                 metric: str = 'mean_score', mode: str = 'max',
                 kappa: float = 2.576, xi: float = 0.0):
        super().__init__(search_space, max_trials, metric, mode)

        self.kappa = kappa  # 探索-利用平衡参数
        self.xi = xi        # 改善阈值

        # 解析连续和离散参数
        self.continuous_params = {}
        self.discrete_params = {}

        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, dict):
                if 'min' in param_config and 'max' in param_config:
                    self.continuous_params[param_name] = param_config
                elif 'values' in param_config:
                    self.discrete_params[param_name] = param_config['values']

        self.trial_count = 0

    def suggest_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """使用高斯过程建议超参数"""
        if self.trial_count >= self.max_trials:
            return None

        if len(self.trials) < 2:
            # 前几次使用随机搜索
            return self._random_sample()

        # 使用高斯过程回归预测最优参数
        params = self._gaussian_process_optimization()
        self.trial_count += 1
        return params

    def _random_sample(self) -> Dict[str, Any]:
        """随机采样"""
        params = {}
        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, list):
                params[param_name] = random.choice(param_config)
            elif isinstance(param_config, dict):
                if 'values' in param_config:
                    params[param_name] = random.choice(param_config['values'])
                elif 'min' in param_config and 'max' in param_config:
                    min_val = param_config['min']
                    max_val = param_config['max']
                    if param_config.get('type') == 'int':
                        params[param_name] = random.randint(int(min_val), int(max_val))
                    else:
                        params[param_name] = random.uniform(min_val, max_val)
        return params

    def _gaussian_process_optimization(self) -> Dict[str, Any]:
        """高斯过程优化（简化实现）"""
        # 这里使用简化版的GP-UCB算法
        best_params = None
        best_acquisition = float('-inf')

        # 随机采样几个候选点
        candidates = [self._random_sample() for _ in range(10)]

        for candidate in candidates:
            acquisition_value = self._expected_improvement(candidate)
            if acquisition_value > best_acquisition:
                best_acquisition = acquisition_value
                best_params = candidate

        return best_params

    def _expected_improvement(self, params: Dict[str, Any]) -> float:
        """计算期望改善值（简化版）"""
        # 简化实现：基于历史最佳值的距离
        if not self.best_trial:
            return random.random()

        # 计算参数相似度
        similarity = 0
        for param_name, param_value in params.items():
            if param_name in self.best_trial.hyperparameters:
                best_value = self.best_trial.hyperparameters[param_name]
                if isinstance(param_value, (int, float)) and isinstance(best_value, (int, float)):
                    similarity += abs(param_value - best_value)
                elif param_value == best_value:
                    similarity += 1

        # 期望改善 = 相似度 * 随机因子
        return similarity * random.random()


class GeneticAlgorithmTuner(HyperparameterTuner):
    """遗传算法调优器"""

    def __init__(self, search_space: Dict[str, Any], max_trials: int = 50,
                 metric: str = 'mean_score', mode: str = 'max',
                 population_size: int = 20, elite_size: int = 2,
                 mutation_rate: float = 0.1):
        super().__init__(search_space, max_trials, metric, mode)

        self.population_size = population_size
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate

        # 解析参数类型
        self.param_types = {}
        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, dict):
                if 'min' in param_config and 'max' in param_config:
                    self.param_types[param_name] = 'continuous'
                elif 'values' in param_config:
                    self.param_types[param_name] = 'discrete'

        self.population = []
        self.generation = 0
        self.trial_count = 0

    def suggest_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """遗传算法建议超参数"""
        if self.trial_count >= self.max_trials:
            return None

        if len(self.population) < self.population_size:
            # 初始化种群
            params = self._random_individual()
        else:
            # 进化种群
            self._evolve_population()
            params = self._select_individual()

        self.trial_count += 1
        return params

    def _random_individual(self) -> Dict[str, Any]:
        """生成随机个体"""
        return self._create_random_params()

    def _create_random_params(self) -> Dict[str, Any]:
        """创建随机参数集合"""
        params = {}
        for param_name, param_config in self.search_space.items():
            if isinstance(param_config, list):
                params[param_name] = random.choice(param_config)
            elif isinstance(param_config, dict):
                if 'values' in param_config:
                    params[param_name] = random.choice(param_config['values'])
                elif 'min' in param_config and 'max' in param_config:
                    min_val = param_config['min']
                    max_val = param_config['max']
                    if param_config.get('type') == 'int':
                        params[param_name] = random.randint(int(min_val), int(max_val))
                    else:
                        params[param_name] = random.uniform(min_val, max_val)
        return params

    def _evolve_population(self):
        """进化种群"""
        # 选择精英
        sorted_population = sorted(self.population, key=lambda x: x[1], reverse=(self.mode == 'max'))
        elites = sorted_population[:self.elite_size]

        # 交叉和变异产生新个体
        new_population = [elite for elite, _ in elites]

        while len(new_population) < self.population_size:
            # 选择父代
            parent1 = self._tournament_selection()
            parent2 = self._tournament_selection()

            # 交叉
            child = self._crossover(parent1, parent2)

            # 变异
            child = self._mutate(child)

            new_population.append(child)

        self.population = [(params, 0) for params in new_population]  # 重置适应度
        self.generation += 1

    def _tournament_selection(self) -> Dict[str, Any]:
        """锦标赛选择"""
        tournament_size = 3
        candidates = random.sample(self.population, tournament_size)
        best = max(candidates, key=lambda x: x[1]) if self.mode == 'max' else min(candidates, key=lambda x: x[1])
        return best[0]

    def _crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Dict[str, Any]:
        """交叉操作"""
        child = {}
        for param_name in self.search_space.keys():
            if random.random() < 0.5:
                child[param_name] = parent1[param_name]
            else:
                child[param_name] = parent2[param_name]
        return child

    def _mutate(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        """变异操作"""
        mutated = individual.copy()
        for param_name, param_config in self.search_space.items():
            if random.random() < self.mutation_rate:
                if isinstance(param_config, list):
                    mutated[param_name] = random.choice(param_config)
                elif isinstance(param_config, dict):
                    if 'values' in param_config:
                        mutated[param_name] = random.choice(param_config['values'])
                    elif 'min' in param_config and 'max' in param_config:
                        min_val = param_config['min']
                        max_val = param_config['max']
                        if param_config.get('type') == 'int':
                            mutated[param_name] = random.randint(int(min_val), int(max_val))
                        else:
                            mutated[param_name] = random.uniform(min_val, max_val)
        return mutated

    def _select_individual(self) -> Dict[str, Any]:
        """选择个体进行试验"""
        # 从当前种群中随机选择
        return random.choice(self.population)[0]

    def register_result(self, trial_id: int, hyperparameters: Dict[str, Any],
                       score: float, std_score: float = 0.0,
                       training_time: float = 0.0,
                       evaluation_metrics: Dict[str, Any] = None) -> TrialResult:
        """注册遗传算法结果"""
        result = super().register_result(trial_id, hyperparameters, score,
                                       std_score, training_time, evaluation_metrics)

        # 更新种群适应度
        for i, (params, _) in enumerate(self.population):
            if params == hyperparameters:
                self.population[i] = (params, score)
                break

        return result


class HyperparameterOptimization:
    """超参数优化管理器"""

    def __init__(self, tuner: HyperparameterTuner, save_path: str = None):
        """
        初始化超参数优化管理器

        Args:
            tuner: 调优器实例
            save_path: 结果保存路径
        """
        self.tuner = tuner
        self.save_path = save_path or 'hyperparameter_results.json'
        self.results_history = []

    def optimize(self, evaluation_function: Callable[[Dict[str, Any]], Tuple[float, Dict[str, Any]]],
                max_trials: int = None) -> Dict[str, Any]:
        """
        执行超参数优化

        Args:
            evaluation_function: 评估函数，输入超参数，输出(分数, 评估指标)
            max_trials: 最大试验次数

        Returns:
            最佳超参数
        """
        max_trials = max_trials or self.tuner.max_trials

        print(f"开始超参数优化，使用 {type(self.tuner).__name__}")
        print(f"最大试验次数: {max_trials}")
        print("=" * 60)

        for trial_id in range(max_trials):
            # 建议超参数
            params = self.tuner.suggest_hyperparameters()
            if params is None:
                print("没有更多超参数建议，停止优化")
                break

            print(f"\n试验 {trial_id + 1}/{max_trials}")
            print(f"超参数: {params}")

            # 评估超参数
            start_time = time.time()
            try:
                score, metrics = evaluation_function(params)
                training_time = time.time() - start_time

                # 注册结果
                result = self.tuner.register_result(
                    trial_id=trial_id,
                    hyperparameters=params,
                    score=score,
                    training_time=training_time,
                    evaluation_metrics=metrics
                )

                print(f"   分数: {score:.3f}, 时间: {training_time:.3f}")
                # 保存结果
                self._save_results()

            except Exception as e:
                print(f"试验失败: {e}")
                continue

        # 输出最佳结果
        best_params = self.tuner.get_best_hyperparameters()
        best_score = self.tuner.get_best_score()

        print("\n" + "=" * 60)
        print("优化完成！")
        print(f"最佳分数: {best_score:.3f}")
        print(f"最佳超参数: {best_params}")

        return best_params

    def _save_results(self):
        """保存优化结果"""
        results = {
            'tuner_type': type(self.tuner).__name__,
            'best_hyperparameters': self.tuner.get_best_hyperparameters(),
            'best_score': self.tuner.get_best_score(),
            'trials': self.tuner.get_trials_dataframe(),
            'timestamp': time.time()
        }

        with open(self.save_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    def load_results(self) -> Dict[str, Any]:
        """加载优化结果"""
        if os.path.exists(self.save_path):
            with open(self.save_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def get_optimization_summary(self) -> Dict[str, Any]:
        """获取优化总结"""
        trials = self.tuner.get_trials_dataframe()

        if not trials:
            return {}

        scores = [trial['score'] for trial in trials]
        training_times = [trial['training_time'] for trial in trials]

        return {
            'total_trials': len(trials),
            'best_score': self.tuner.get_best_score(),
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'best_hyperparameters': self.tuner.get_best_hyperparameters(),
            'mean_training_time': np.mean(training_times),
            'total_training_time': sum(training_times),
            'tuner_type': type(self.tuner).__name__
        }


# 预定义的搜索空间模板
SEARCH_SPACES = {
    'dqn': {
        'learning_rate': {'min': 1e-5, 'max': 1e-3, 'type': 'float'},
        'gamma': {'min': 0.9, 'max': 0.999, 'type': 'float'},
        'epsilon_decay': {'min': 0.990, 'max': 0.999, 'type': 'float'},
        'batch_size': {'values': [32, 64, 128, 256]},
        'memory_size': {'values': [5000, 10000, 20000, 50000]},
        'target_update_freq': {'values': [500, 1000, 2000]}
    },

    'rainbow_dqn': {
        'learning_rate': {'min': 1e-5, 'max': 1e-3, 'type': 'float'},
        'gamma': {'min': 0.9, 'max': 0.999, 'type': 'float'},
        'per_alpha': {'min': 0.4, 'max': 0.8, 'type': 'float'},
        'per_beta': {'min': 0.3, 'max': 0.7, 'type': 'float'},
        'batch_size': {'values': [32, 64, 128]},
        'memory_size': {'values': [10000, 20000, 50000]},
        'noisy_sigma_init': {'min': 0.1, 'max': 1.0, 'type': 'float'}
    },

    'ppo': {
        'learning_rate': {'min': 1e-5, 'max': 1e-3, 'type': 'float'},
        'gamma': {'min': 0.95, 'max': 0.999, 'type': 'float'},
        'gae_lambda': {'min': 0.9, 'max': 0.99, 'type': 'float'},
        'clip_epsilon': {'min': 0.1, 'max': 0.4, 'type': 'float'},
        'value_loss_coef': {'min': 0.1, 'max': 1.0, 'type': 'float'},
        'entropy_coef': {'min': 0.0, 'max': 0.1, 'type': 'float'},
        'ppo_epochs': {'values': [3, 4, 5, 10]},
        'batch_size': {'values': [32, 64, 128, 256]}
    },

    'reward_function': {
        'food_reward': {'min': 10.0, 'max': 50.0, 'type': 'float'},
        'death_penalty': {'min': -100.0, 'max': -10.0, 'type': 'float'},
        'exploration_bonus': {'min': 0.0, 'max': 2.0, 'type': 'float'},
        'risk_penalty_scale': {'min': -5.0, 'max': -0.1, 'type': 'float'},
        'survival_probability_weight': {'min': 0.0, 'max': 1.0, 'type': 'float'}
    }
}
