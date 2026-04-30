"""Unit tests for attitude kinematics."""

import numpy as np
import pytest
from StarSim.core.attitude import q_to_a, q_dot, rk4_kin


class TestAttitudeKinematics:
    """Tests for quaternion-based attitude kinematics."""

    def test_q_to_a_identity(self):
        """Identity quaternion gives identity attitude matrix."""
        q = np.array([0, 0, 0, 1])  # identity quaternion
        A = q_to_a(q)
        assert pytest.approx(A, rel=1e-10) == np.eye(3)

    def test_q_to_a_orthogonal(self):
        """Attitude matrix from quaternion should be orthogonal."""
        q = np.array([0.1, 0.2, 0.3, 0.9])
        A = q_to_a(q)
        # A @ A.T should be identity
        should_be_identity = A @ A.T
        assert pytest.approx(should_be_identity, rel=1e-10) == np.eye(3)

    def test_q_to_a_det_one(self):
        """Attitude matrix should have determinant +1 (proper rotation)."""
        q = np.array([0.1, 0.2, 0.3, 0.9])
        A = q_to_a(q)
        assert pytest.approx(np.linalg.det(A), rel=1e-10) == 1.0

    def test_q_dot_shape(self):
        """q_dot returns 4-element vector."""
        q = np.array([0.1, 0.2, 0.3, 0.9])
        w = np.array([0.01, 0.02, 0.03])
        result = q_dot(w, q)
        assert result.shape == (4,)

    def test_rk4_kin_no_motion(self):
        """Zero angular velocity keeps quaternion unchanged."""
        q0 = np.array([0.1, 0.2, 0.3, 0.9])
        w = np.array([0.0, 0.0, 0.0])
        q1 = rk4_kin(dt=0.1, w=w, x=q0, flag='quat')
        assert pytest.approx(q1, rel=1e-10) == q0

    def test_rk4_kin_small_rotation(self):
        """Small dt rotation produces small quaternion change."""
        q0 = np.array([0, 0, 0, 1])
        w = np.array([0.1, 0.0, 0.0])  # rotation about x
        q1 = rk4_kin(dt=0.01, w=w, x=q0, flag='quat')
        # Quaternion should still be normalized
        norm = np.linalg.norm(q1)
        assert pytest.approx(norm, rel=1e-6) == 1.0

    def test_rk4_kin_near_normalized(self):
        """RK4 integration should approximately preserve quaternion normalization."""
        q0 = np.array([0.1, 0.2, 0.3, 0.9])
        w = np.array([0.01, 0.02, 0.03])
        q1 = rk4_kin(dt=0.1, w=w, x=q0, flag='quat')
        norm = np.linalg.norm(q1)
        # RK4 introduces small norm drift; re-normalize for attitude use
        assert 0.95 < norm < 1.05

    def test_rk4_kin_deterministic(self):
        """RK4 with same inputs gives same output."""
        q0 = np.array([0.1, 0.2, 0.3, 0.9])
        w = np.array([0.01, 0.02, 0.03])
        q1a = rk4_kin(dt=0.1, w=w, x=q0, flag='quat')
        q1b = rk4_kin(dt=0.1, w=w, x=q0, flag='quat')
        assert pytest.approx(q1a, rel=1e-10) == q1b
