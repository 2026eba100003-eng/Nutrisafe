import ast
import os
import py_compile
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import app  # noqa: E402


def test_required_files_exist():
    """Verify core repository deliverables exist."""
    assert (ROOT_DIR / "app.py").is_file(), "app.py is missing"
    assert (ROOT_DIR / "requirements.txt").is_file(), "requirements.txt is missing"
    assert (ROOT_DIR / "README.md").is_file(), "README.md is missing"
    assert (ROOT_DIR / ".gitignore").is_file(), ".gitignore is missing"


def test_app_compiles_cleanly():
    """Ensure app.py has zero syntax errors."""
    py_compile.compile(str(ROOT_DIR / "app.py"), doraise=True)


def test_no_hardcoded_secrets():
    """Ensure no Google API keys or secrets are hardcoded in the repository."""
    source = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert "AIza" not in source, "Hardcoded Google API key detected!"
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "secrets.toml" in gitignore, ".streamlit/secrets.toml must be in .gitignore"


def test_accessibility_compliance():
    """Verify WCAG accessibility features (help tooltips, ARIA live regions, captions, TTS)."""
    source = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    help_kwargs = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "help":
            help_kwargs += 1

    assert help_kwargs >= 5, "Expected at least 5 accessible help= descriptions on UI controls"
    assert 'aria-live="polite"' in source, "Missing ARIA live region for screen readers"
    assert "st.caption" in source, "Missing st.caption metadata for assistive context"
    assert "st.audio" in source, "Missing audio readout component for visually impaired users"


def test_input_sanitization_and_image_validation():
    """Verify XSS/control character sanitization and invalid image rejection."""
    dirty = "<script>alert('xss')</script>\x00Metformin"
    cleaned = app.sanitize_text(dirty)
    assert "<script>" not in cleaned
    assert "\x00" not in cleaned
    assert app.validate_image_bytes(b"not-a-valid-image") is False
    assert app.validate_image_bytes(b"") is False


def test_food_drug_interaction_detection():
    """Verify clinical conflict detection between antibiotics/statins and food items."""
    alerts = app.check_food_drug_interactions(
        medicines=["Ciprofloxacin 500 mg"],
        foods=["2 glasses of milk", "4 rotis"],
    )
    assert len(alerts) == 1
    assert alerts[0]["severity"] == "HIGH"
    assert "ciprofloxacin" in alerts[0]["drug_keyword"]

    safe = app.check_food_drug_interactions(
        medicines=["Vitamin C 500 mg"],
        foods=["4 rotis"],
    )
    assert safe == []


def test_gemini_vision_analysis_mocked():
    """Test structured label extraction using a mocked Gemini client."""
    mock_json = (
        '{"item_type":"medicine","name":"Paracetamol 650 mg",'
        '"active_ingredients":["Paracetamol 650 mg"],'
        '"dosage_or_serving":"1 tablet every 6 hours as needed",'
        '"expiry_date":"09/2027",'
        '"dietary_warnings":["Avoid alcohol while taking Paracetamol."],'
        '"voice_summary":"This is Paracetamol 650 milligrams. Avoid alcohol while taking this medicine."}'
    )
    mock_response = MagicMock()
    mock_response.text = mock_json

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch.object(app.genai, "Client", return_value=mock_client):
        result = app.analyze_label_with_gemini(
            image_bytes=b"fake_jpeg_bytes",
            scan_mode="Medicine / Pill Strip",
            api_key="test_dummy_key",
        )
        assert result.name == "Paracetamol 650 mg"
        assert result.expiry_date == "09/2027"
        assert len(result.dietary_warnings) == 1
      
