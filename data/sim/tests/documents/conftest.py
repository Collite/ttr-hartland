"""Facts shaped like the inventory rows and their document joins."""

import pytest


@pytest.fixture
def facts() -> dict[str, dict[str, str]]:
    return {
        "customer": {"name": "Potraviny U Lípy"},
        "document": {"sender_name": "Jana Malá"},
        "invoice": {"number": "F-2025-0127"},
        "sku": {"name_cs": "Harcafé Gold 200 g", "nickname_cs": "zlatá káva"},
        "return": {"qty_cases": "2", "reason_cs": "poškozený obal"},
        "return_request": {"requested_resolution_cs": "výměnu zboží"},
        "complaint": {"issue_cs": "rozbité sklenice", "requested_action_cs": "prověření dodávky"},
        "promotion": {
            "code": "PR-2025-10-014",
            "name": "Podzimní nabídka",
            "goal": "rozšířit nabídku v prodejnách",
            "mechanic_cs": "druhý kus za polovinu",
            "valid_from": "6. 10. 2025",
            "valid_to": "19. 10. 2025",
            "eligibility_cs": "samostatné prodejny",
            "exclusions_cs": "slevy na stejné zboží",
            "estimated_budget": "24 000",
            "target_uplift_pct": "8",
            "owner_name": "Lucie Veselá",
        },
        "price_list": {"code": "C-2025-11", "valid_from": "1. 11. 2025", "summary_cs": "úprava cen kávy"},
        "announcement": {"name_cs": "Harcafé Jemná", "launch_on": "3. 11. 2025", "summary_cs": "jemná směs"},
        "policy": {
            "title_cs": "Pravidla pro vystavení zboží",
            "version": "3",
            "effective_on": "1. 11. 2025",
            "change_cs": "stojany zůstávají u pokladny",
        },
        "campaign": {"name_cs": "Podzimní nabídka", "goal_cs": "oslovit nové prodejny", "owner_name": "Lucie Veselá"},
        "competitor": {"name": "Kavalír", "product_cs": "zrnková káva", "finding_cs": "sleva na druhý balíček"},
    }
