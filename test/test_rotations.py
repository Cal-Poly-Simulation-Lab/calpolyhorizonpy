import calpolyhorizonpy as cph
import numpy as np

def test_Cx_45_degrees():
    """
    Docstring for test_Cx_45_degrees
    """
    theta = np.pi / 4  # 45 degrees
    Cx_matrix = cph.Cx(theta)
    expected_Cx = np.array([[1, 0, 0],
                            [0, np.cos(theta), np.sin(theta)],
                            [0, -np.sin(theta), np.cos(theta)]])
    assert np.allclose(Cx_matrix, expected_Cx), "Cx rotation matrix is incorrect."

def test_Cx_90_degrees():
    """
    Docstring for test_Cx_90_degrees
    """
    theta = np.pi / 2  # 90 degrees
    Cx_matrix = cph.Cx(theta)
    expected_Cx = np.array([[1, 0, 0],
                            [0, 0, 1],
                            [0, -1, 0]])
    assert np.allclose(Cx_matrix, expected_Cx), "Cx rotation matrix is incorrect."

def test_Cx_return_type():
    """
    Docstring for test_Cx_return_type
    """
    theta = np.pi / 4  # 45 degrees
    Cx_matrix = cph.Cx(theta)
    assert isinstance(Cx_matrix, np.ndarray), "Cx did not return a numpy ndarray."

def test_Cy():
    """
    Docstring for test_Cy
    """
    theta = np.pi / 4  # 45 degrees
    Cy_matrix = cph.Cy(theta)
    expected_Cy = np.array([[np.cos(theta), 0, -np.sin(theta)],
                            [0, 1, 0],
                            [np.sin(theta), 0, np.cos(theta)]])
    assert np.allclose(Cy_matrix, expected_Cy), "Cy rotation matrix is incorrect."

def test_Cy_return_type():
    """
    Docstring for test_Cy_return_type
    """
    theta = np.pi / 4  # 45 degrees
    Cy_matrix = cph.Cy(theta)
    assert isinstance(Cy_matrix, np.ndarray), "Cy did not return a numpy ndarray."

def test_Cz():
    """
    Docstring for test_Cz
    """
    theta = np.pi / 4  # 45 degrees
    Cz_matrix = cph.Cz(theta)
    expected_Cz = np.array([[np.cos(theta), np.sin(theta), 0],
                            [-np.sin(theta), np.cos(theta), 0],
                            [0, 0, 1]])
    assert np.allclose(Cz_matrix, expected_Cz), "Cz rotation matrix is incorrect."

def test_Cz_return_type():
    """
    Docstring for test_Cz_return_type
    """
    theta = np.pi / 4  # 45 degrees
    Cz_matrix = cph.Cz(theta)
    assert isinstance(Cz_matrix, np.ndarray), "Cz did not return a numpy ndarray."

def test_dcm_2_EulerAngles():
    """
    Docstring for test_dcm_2_EulerAngles
    """
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    euler_angles = cph.dcm_2_EulerAngles(C)
    expected_angles = np.array([[np.pi / 4], [np.pi / 6], [np.pi / 3]])
    assert np.allclose(euler_angles, expected_angles, atol=1e-6), "Euler angles conversion is incorrect."

def test_dcm_2_EulerAngles_return_type():
    """
    Docstring for test_dcm_2_EulerAngles_return_type
    """
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    euler_angles = cph.dcm_2_EulerAngles(C)
    assert isinstance(euler_angles, np.ndarray), "dcm_2_EulerAngles did not return a numpy ndarray."

def test_dcm_2_EulerAngles_shape():
    """
    Docstring for test_dcm_2_EulerAngles_shape
    """
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    euler_angles = cph.dcm_2_EulerAngles(C)
    assert euler_angles.shape == (3, 1), "dcm_2_EulerAngles did not return a 3x1 vector."


def test_dcm_2_quat_simple():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Simple")
    # Expected quaternion values can be precomputed or verified with a reliable source
    expected_quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    assert np.allclose(quat, expected_quat, atol=1e-6), "Quaternion conversion is incorrect."

def test_dcm_2_quat_simple_return_type():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Simple")
    assert isinstance(quat, np.ndarray), "dcm_2_quat did not return a numpy ndarray."

def test_dcm_2_quat_stanley():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Stanley")
    # Expected quaternion values can be precomputed or verified with a reliable source
    expected_quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    assert np.allclose(quat, expected_quat, atol=1e-6), "Quaternion conversion is incorrect."

def test_dcm_2_quat_stanley_return_type():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Stanley")
    assert isinstance(quat, np.ndarray), "dcm_2_quat did not return a numpy ndarray."

def test_dcm_2_quat_slight_advanced():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Slightly Advanced")
    # Expected quaternion values can be precomputed or verified with a reliable source
    expected_quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    assert np.allclose(quat, expected_quat, atol=1e-6), "Quaternion conversion is incorrect."

def test_dcm_2_quat_slight_advanced_return_type():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    quat = cph.dcm_2_quat(C, conversion_method="Slightly Advanced")
    assert isinstance(quat, np.ndarray), "dcm_2_quat did not return a numpy ndarray."

def test_dcm_2_quat_invalid_method():
    """"""
    C = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    try:
        quat = cph.dcm_2_quat(C, conversion_method="InvalidMethod")
    except ValueError as e:
        assert str(e) == "Invalid conversion method specified.", "Incorrect error message for invalid conversion method."
    else:
        assert False, "ValueError not raised for invalid conversion method."

def test_q_2_dcm():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    expected_dcm = cph.Cx(np.pi / 4) @ cph.Cy(np.pi / 6) @ cph.Cz(np.pi / 3)
    assert np.allclose(dcm, expected_dcm, atol=1e-6), "DCM conversion from quaternion is incorrect."
def test_q_2_dcm_return_type():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    assert isinstance(dcm, np.ndarray), "q_2_dcm did not return a numpy ndarray."
def test_q_2_dcm_shape():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    assert dcm.shape == (3, 3), "q_2_dcm did not return a 3x3 matrix."

def q_2_euler_angles_test():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    euler_angles = cph.dcm_2_EulerAngles(dcm)
    expected_angles = np.array([[np.pi / 4], [np.pi / 6], [np.pi / 3]])
    assert np.allclose(euler_angles, expected_angles, atol=1e-6), "Euler angles conversion from quaternion is incorrect."

def test_q_2_euler_angles_return_type():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    euler_angles = cph.dcm_2_EulerAngles(dcm)
    assert isinstance(euler_angles, np.ndarray), "Euler angles conversion did not return a numpy ndarray."
def test_q_2_euler_angles_shape():
    """"""
    quat = np.array([[0.20056212], [0.39190384], [0.36042341], [0.82236317]])
    dcm = cph.q_2_dcm(quat)
    euler_angles = cph.dcm_2_EulerAngles(dcm)
    assert euler_angles.shape == (3, 1), "Euler angles conversion did not return a 3x1 vector."