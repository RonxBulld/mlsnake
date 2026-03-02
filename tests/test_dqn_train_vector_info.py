from snake_agents_impl.dqn_train_vector_info import (
    _extract_ate_food,
    _extract_end_reason,
    _extract_final_observation,
)


def test_extract_ate_food_reads_dict_of_arrays():
    infos = {"ate_food": [False, True]}
    assert _extract_ate_food(infos, 0) is False
    assert _extract_ate_food(infos, 1) is True


def test_extract_end_reason_prefers_final_info():
    infos = {
        "final_info": [{"reason": "collision"}, {"reason": "starvation"}],
        "reason": ["terminal", "time_limit"],
    }
    assert _extract_end_reason(infos, 0) == "collision"
    assert _extract_end_reason(infos, 1) == "starvation"


def test_extract_end_reason_falls_back_to_reason_array():
    infos = {"final_info": [None], "reason": ["time_limit"]}
    assert _extract_end_reason(infos, 0) == "time_limit"


def test_extract_final_observation_returns_default_when_missing():
    default_obs = object()
    assert _extract_final_observation({}, 0, default_obs) is default_obs

    infos = {"final_observation": ["obs0", "obs1"]}
    assert _extract_final_observation(infos, 1, default_obs) == "obs1"
