from domain.model_registry import should_promote_champion


def test_promotion_requires_minimum_and_improvement():
    assert should_promote_champion(0.95, 0.90, 0.80)
    assert not should_promote_champion(0.79, 0.70, 0.80)
    assert not should_promote_champion(0.90, 0.90, 0.80)
