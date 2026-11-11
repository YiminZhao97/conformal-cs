import pytest
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True)
def manuscript_thread_limits():
    # The manuscript job scripts limit BLAS to one thread. The isotonic risk
    # optimizer is sensitive to arithmetic order near its stopping tolerance.
    with threadpool_limits(limits=1):
        yield

