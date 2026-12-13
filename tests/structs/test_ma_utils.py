from types import SimpleNamespace

import pytest

import swarms


@pytest.mark.parametrize(
    "build",
    [
        lambda team: swarms.GroupChat(agents=team, auto_equip=False),
        lambda team: swarms.LLMCouncil(council_members=team),
        lambda team: swarms.MixtureOfAgents(agents=team),
        lambda team: swarms.MultiAgentRouter(agents=team),
    ],
)
def test_structures_reject_agents_that_share_a_name(build):
    twins = [
        SimpleNamespace(agent_name="Twin", description="")
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="Duplicate agent name"):
        build(twins)


@pytest.mark.parametrize(
    "conversation_factory, expected_rows",
    [
        (lambda: swarms.Conversation(time_enabled=False), 1),
        (lambda: None, 0),
    ],
)
def test_list_all_agents_adds_the_collaboration_prompt_to_the_conversation(
    conversation_factory, expected_rows
):
    from swarms.structs.ma_utils import list_all_agents

    conversation = conversation_factory()
    team = [
        SimpleNamespace(
            agent_name="Silent", description=None, system_prompt=None
        )
    ]

    roster = list_all_agents(
        team,
        conversation=conversation,
        add_to_conversation=True,
        add_collaboration_prompt=True,
    )

    assert "| Silent |  |" in roster
    assert "Fundamental Collaboration Principles" in roster
    rows = conversation.conversation_history if conversation else []
    assert [row["content"] for row in rows] == [
        roster
    ] * expected_rows
