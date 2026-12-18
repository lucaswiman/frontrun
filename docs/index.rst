:og:description: Frontrun is a deterministic concurrency testing library for Python. It reproduces race conditions with DPOR, bytecode exploration and trace markers, including on free-threaded (no-GIL) Python.

.. meta::
   :description: Frontrun is a deterministic concurrency testing library for Python. It reproduces race conditions with DPOR, bytecode exploration and trace markers, including on free-threaded (no-GIL) Python.

Frontrun Documentation
======================

Deterministic concurrency testing for Python.

Frontrun lets you test how threads, asyncio tasks, or Python processes
interleave. Write an invariant and let the scheduler look for an ordering
that breaks it. For example, the :doc:`quickstart` shows exactly how two
threads can lose an increment. You can run the same test on standard
and free-threaded Python (3.14t and 3.15t).

Four approaches, in order of decreasing interpretability:

1. **DPOR** --- systematic exploration of conflicting operations
   within the search bounds, with causal conflict analysis.
2. **Bytecode exploration** --- random opcode-level schedules that often find
   races very efficiently, including races invisible to DPOR.
3. **Marker schedule exploration** --- exhaustive exploration of all
   interleavings at the ``# frontrun:`` marker level.  Much smaller search
   space than bytecode exploration, with completeness guarantees.
4. **Trace markers** --- comment-based synchronization points for reproducing
   a known race window.

The DPOR engine also drives **cross-process exploration**: the same
``frontrun.explore(...)`` interface applied to separate Python processes that
contend on shared external state (SQL and Redis).

Time itself can be scheduled: with ``clock="virtual"`` sleeps cost zero wall
time and TTL expiry becomes reachable, and with ``clock="explored"`` timer
firings are explored against other operations like any other interleaving
choice — see :doc:`virtual_clock`.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   quickstart
   design-principles
   approaches
   case_studies
   dpor_guide
   dpor
   vector-clocks
   search_strategies
   examples
   orm_race
   sql-technical-details
   redis
   cross_process
   virtual_clock
   trace_filtering
   internals
   api_reference


Getting Started
---------------

Pass a state factory, workers, and an invariant to :func:`frontrun.explore`.
The default DPOR search looks for a schedule that violates the invariant.

.. code-block:: python

   import frontrun

   class Counter:
       def __init__(self):
           self.value = 0

       def increment(self):
           temp = self.value
           self.value = temp + 1

   def test_increment_is_atomic():
       result = frontrun.explore(
           setup=Counter,
           workers=Counter.increment,
           count=2,
           invariant=lambda c: c.value == 2,
       )
       result.assert_holds()  # fails with the exact racy interleaving

Start with :doc:`quickstart`, then :doc:`dpor_guide` for systematic race
finding. For races frontrun has found in real, unmodified PyPI packages, see
:doc:`case_studies`.


Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
