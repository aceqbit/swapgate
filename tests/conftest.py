import pytest

from swapgate.cases import generate
from swapgate.world import World


@pytest.fixture(scope="session")
def cases():
    return generate(60)


@pytest.fixture
def world(cases, request):
    w = World(f"sg_test_{abs(hash(request.node.nodeid)) % 10**8}").create(cases)
    yield w
    w.destroy()
