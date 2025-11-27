#!/usr/bin/env python3
"""Simple test script to verify the unified framework works."""

def test_imports():
    """Test that all imports work."""
    try:
        from rl_framework import (
            PPOConfig, REINFORCEConfig, A2CConfig, TRPOConfig, VMPOConfig,
            create_algorithm, run_experiment
        )
        print("[OK] All imports successful")
        return True
    except ImportError as e:
        print(f"[FAIL] Import failed: {e}")
        return False

def test_algorithm_creation():
    """Test algorithm creation for all algorithms."""
    from rl_framework import (
        PPOConfig, REINFORCEConfig, A2CConfig, TRPOConfig, VMPOConfig,
        create_algorithm
    )

    algorithms = [
        ('ppo', PPOConfig),
        ('reinforce', REINFORCEConfig),
        ('a2c', A2CConfig),
        ('trpo', TRPOConfig),
        ('vmpo', VMPOConfig),
    ]

    for algo_name, config_class in algorithms:
        try:
            config = config_class(
                env_id='CartPole-v1',
                total_timesteps=1000,
                num_envs=1
            )
            algo = create_algorithm(config)
            print(f"[OK] {algo_name.upper()} algorithm created successfully")
        except Exception as e:
            print(f"[FAIL] {algo_name.upper()} algorithm creation failed: {e}")
            return False

    return True

def test_config_validation():
    """Test configuration validation."""
    from rl_framework import PPOConfig, create_algorithm

    try:
        # Valid config
        config = PPOConfig(env_id='CartPole-v1', total_timesteps=1000, num_envs=1)
        algo = create_algorithm(config)
        print("[OK] Config validation works")

        # Test invalid config (wrong config type)
        from rl_framework import RLConfig
        invalid_config = RLConfig(algorithm_name='ppo')  # Wrong config type
        try:
            algo = create_algorithm(invalid_config)
            print("[FAIL] Config validation failed - should have caught wrong config type")
            return False
        except Exception:
            print("[OK] Config validation correctly rejects invalid config")

        return True
    except Exception as e:
        print(f"[FAIL] Config validation test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing Unified Policy Gradient Framework")
    print("=" * 50)

    tests = [
        test_imports,
        test_algorithm_creation,
        test_config_validation,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        print(f"\nRunning {test.__name__}...")
        if test():
            passed += 1

    print("\n" + "=" * 50)
    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All tests passed! Framework is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
