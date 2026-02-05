import google.generativeai as genai
import logging
import os
from google.api_core import exceptions

class GeminiScoringService:
    def __init__(self, rubric_path="docs/rubric.md", log_path="logs/scoring.log"):
        # Configure logging
        self.logger = logging.getLogger("GeminiScoringService")
        self.logger.setLevel(logging.ERROR)

        # Check if handler already exists to avoid duplicates
        if not self.logger.handlers:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            handler = logging.FileHandler(log_path)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Load rubric
        try:
            with open(rubric_path, "r") as f:
                self.rubric = f.read()
        except FileNotFoundError:
            self.logger.error(f"Rubric file not found at {rubric_path}")
            raise

        # Initialize Gemini API
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            self.logger.warning("GEMINI_API_KEY not found in environment variables.")
            self.model = None
        else:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-pro')

    def score_assessment(self, response_text):
        if not self.model:
            self.logger.error("Gemini model not initialized. Check API key.")
            return None

        prompt = f"""
Using the following rubric, score the candidate's response.

Rubric:
{self.rubric}

Candidate Response:
{response_text}

Provide only the numerical score.
"""
        try:
            response = self.model.generate_content(prompt)

            # Extract text
            try:
                score_text = response.text.strip()
            except ValueError:
                 # response.text raises ValueError if the response was blocked by safety filters
                self.logger.error("Response was blocked by safety filters or contains no text.")
                return None

            # Parse integer
            try:
                score = int(score_text)
                return score
            except ValueError:
                self.logger.error(f"Failed to parse score from response: {score_text}")
                return None

        except exceptions.DeadlineExceeded:
            self.logger.error("Gemini API request timed out.")
            return None
        except Exception as e:
            self.logger.error(f"An error occurred during scoring: {str(e)}")
            return None
