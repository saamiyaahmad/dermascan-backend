from main import friendly_code, CLASS_INFO, DISCLAIMER

def test_all_ham10000_codes_have_guidance():
    expected = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}
    assert expected.issubset(CLASS_INFO.keys())

def test_common_class_code_normalization():
    assert friendly_code("MEL") == "mel"
    assert friendly_code("akiec") == "akiec"
    assert friendly_code("Melanoma") == "mel"

def test_melanoma_guidance_is_prompt():
    assert "prompt appointment" in CLASS_INFO["mel"]["next_steps"].lower()

def test_disclaimer_is_explicit():
    assert "not a medical diagnosis" in DISCLAIMER.lower()
