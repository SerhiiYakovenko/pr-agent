# pr_agent/tools/pr_check_standards.py
#
# Custom PR-Agent tool for the workshop's Part B "make it yours" moment.
# Adds a `/check_standards` slash command that reviews the PR diff against team conventions.
#
# Interface verified against the live qodo-ai/pr-agent `main` (2026-05):
#   - tool __init__ signature matches pr_agent/tools/pr_questions.py / pr_reviewer.py
#   - async def run(self)
#   - prompts read via get_settings().pr_check_standards_prompt.{system,user}
# ⚠ DRY-RUN CHECK: confirm these import paths still exist in YOUR fork's version before the day;
#   helper module paths (algo.utils, algo.pr_processing) occasionally move between releases.

import copy
from functools import partial

from jinja2 import Environment, StrictUndefined

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.pr_processing import get_pr_diff, retry_with_fallback_models
from pr_agent.algo.token_handler import TokenHandler
from pr_agent.algo.utils import ModelType
from pr_agent.config_loader import get_settings
from pr_agent.git_providers import get_git_provider
from pr_agent.git_providers.git_provider import get_main_pr_language
from pr_agent.log import get_logger


class PRCheckStandards:
    def __init__(self, pr_url: str, args=None, ai_handler: partial[BaseAiHandler,] = LiteLLMAIHandler):
        self.pr_url = pr_url
        self.git_provider = get_git_provider()(pr_url)
        self.main_pr_language = get_main_pr_language(
            self.git_provider.get_languages(), self.git_provider.get_files()
        )
        self.ai_handler = ai_handler()
        self.ai_handler.main_pr_language = self.main_pr_language

        self.vars = {
            "title": self.git_provider.pr.title,
            "branch": self.git_provider.get_pr_branch(),
            "description": self.git_provider.get_pr_description(),
            "language": self.main_pr_language,
            "diff": "",  # filled in once the token-aware diff is computed
            "commit_messages_str": self.git_provider.get_commit_messages(),
        }
        self.token_handler = TokenHandler(
            self.git_provider.pr,
            self.vars,
            get_settings().pr_check_standards_prompt.system,
            get_settings().pr_check_standards_prompt.user,
        )
        self.patches_diff = None
        self.prediction = None

    async def run(self):
        get_logger().info(f"Checking standards for PR: {self.pr_url}")

        if get_settings().config.publish_output:
            self.git_provider.publish_comment("Checking standards...", is_temporary=True)

        # WEAK = the cheaper/faster model tier — right for a convention check.
        await retry_with_fallback_models(self._prepare_prediction, model_type=ModelType.WEAK)

        pr_comment = self._prepare_pr_output()
        if get_settings().config.publish_output:
            self.git_provider.remove_initial_comment()
            self.git_provider.publish_comment(pr_comment)
        return ""

    async def _prepare_prediction(self, model: str):
        self.patches_diff = get_pr_diff(self.git_provider, self.token_handler, model)
        if self.patches_diff:
            self.prediction = await self._get_prediction(model)
        else:
            get_logger().error("Error getting PR diff")
            self.prediction = ""

    async def _get_prediction(self, model: str) -> str:
        variables = copy.deepcopy(self.vars)
        variables["diff"] = self.patches_diff
        environment = Environment(undefined=StrictUndefined)
        system_prompt = environment.from_string(
            get_settings().pr_check_standards_prompt.system
        ).render(variables)
        user_prompt = environment.from_string(
            get_settings().pr_check_standards_prompt.user
        ).render(variables)
        response, _finish_reason = await self.ai_handler.chat_completion(
            model=model,
            temperature=get_settings().config.temperature,
            system=system_prompt,
            user=user_prompt,
        )
        return response

    def _prepare_pr_output(self) -> str:
        output = (self.prediction or "").strip()
        # Avoid the bot accidentally triggering another command.
        output = output.replace("\n/", "\n /")
        if output.startswith("/"):
            output = " " + output
        return f"### 📏 Standards Check\n{output}\n"
