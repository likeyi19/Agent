"""Recording executor shared by application binding tests."""
from agent.orchestration.error_policy import classified_agent_error
from agent.orchestration.executor import ExecutionOutcome, PlanExecutor
from agent.schemas import ErrorCategory


class WithholdScience(PlanExecutor):
    def __init__(self, registry):
        super().__init__(registry)
        self.plans = []

    def execute(self, plan, **kwargs):
        assert self.preflight(plan).passed
        self.plans.append(plan)
        error = classified_agent_error(category=ErrorCategory.USER_INPUT_ERROR,
            code='TEST_SCIENCE_WITHHELD', exception_type='TestBoundary')
        return ExecutionOutcome((), (error,), ())
