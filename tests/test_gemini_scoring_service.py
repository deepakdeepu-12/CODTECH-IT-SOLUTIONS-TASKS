import unittest
from unittest.mock import patch, MagicMock
import os
import logging
from services.gemini_scoring_service import GeminiScoringService
from google.api_core import exceptions

class TestGeminiScoringService(unittest.TestCase):
    def setUp(self):
        # Clear log file
        with open("logs/scoring.log", "w") as f:
            f.write("")

    @patch('services.gemini_scoring_service.genai')
    @patch('os.getenv')
    def test_initialization_success(self, mock_getenv, mock_genai):
        mock_getenv.return_value = "TEST_KEY"
        service = GeminiScoringService()
        self.assertIsNotNone(service.model)
        mock_genai.configure.assert_called_with(api_key="TEST_KEY")
        mock_genai.GenerativeModel.assert_called_with('gemini-pro')

    @patch('os.getenv')
    def test_initialization_no_key(self, mock_getenv):
        mock_getenv.return_value = None
        service = GeminiScoringService()
        self.assertIsNone(service.model)

    @patch('services.gemini_scoring_service.genai')
    @patch('os.getenv')
    def test_score_assessment_success(self, mock_getenv, mock_genai):
        mock_getenv.return_value = "TEST_KEY"

        # Mock model instance and response
        mock_model_instance = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model_instance

        mock_response = MagicMock()
        mock_response.text = "8"
        mock_model_instance.generate_content.return_value = mock_response

        service = GeminiScoringService()
        score = service.score_assessment("Good answer")

        self.assertEqual(score, 8)

    @patch('services.gemini_scoring_service.genai')
    @patch('os.getenv')
    def test_score_assessment_timeout(self, mock_getenv, mock_genai):
        mock_getenv.return_value = "TEST_KEY"

        mock_model_instance = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model_instance

        # Simulate timeout
        mock_model_instance.generate_content.side_effect = exceptions.DeadlineExceeded("Timeout")

        service = GeminiScoringService()
        score = service.score_assessment("Good answer")

        self.assertIsNone(score)

        # Verify log file contains timeout error
        # Note: Logging is asynchronous/buffered sometimes, but FileHandler usually flushes.
        # We might need to close handlers to flush?
        # Let's inspect the file content.
        with open("logs/scoring.log", "r") as f:
            logs = f.read()
            self.assertIn("Gemini API request timed out", logs)

    @patch('services.gemini_scoring_service.genai')
    @patch('os.getenv')
    def test_score_assessment_invalid_response(self, mock_getenv, mock_genai):
        mock_getenv.return_value = "TEST_KEY"

        mock_model_instance = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model_instance

        mock_response = MagicMock()
        mock_response.text = "Not a number"
        mock_model_instance.generate_content.return_value = mock_response

        service = GeminiScoringService()
        score = service.score_assessment("Good answer")

        self.assertIsNone(score)

        with open("logs/scoring.log", "r") as f:
            logs = f.read()
            self.assertIn("Failed to parse score from response", logs)

if __name__ == '__main__':
    unittest.main()
