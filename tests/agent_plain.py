"""The agent with only its base tools. #112 turned these options on by default; tests of the base
tools and prompt ask for this by name, so they keep testing that and not the default of the day."""

PLAIN_AGENT = dict(
    agent_finish_check="off",
    agent_relation_lookup="off",
    agent_search_filter="off",
    agent_filing_search="off",
    agent_top_up="off",
)
