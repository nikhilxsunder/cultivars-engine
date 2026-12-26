.. meta::
   :description: API reference for cultivars-engine, the numerical engine beneath cultivars: primitives, state-space substrates, estimators, samplers and result records.

Engine API reference
====================

.. py:module:: cultivars_engine

``cultivars-engine`` is the distribution beneath cultivars: the numerical
primitives and model machinery that the public models subclass, call and
re-export. Every cultivars release pins exactly one engine release; this
reference describes |release|. To fit models, install cultivars and start
from its `API reference <cultivars_api_>`__, not from here.

.. admonition:: Most of these names are private
   :class: warning

   Everything under ``_core`` and ``_internals`` can change in any release,
   without notice. Code that imports from them must pin the engine exactly,
   as cultivars does.

Public modules
--------------

cultivars binds ``exceptions``, ``summary`` and ``typing`` under its own
name; the classes are the same objects under either path.

.. autosummary::
   :toctree: api/generated
   :recursive:
   :nosignatures:

   cultivars_engine.exceptions
   cultivars_engine.warnings
   cultivars_engine.summary
   cultivars_engine.typing

Private layers
--------------

``_core`` holds the primitives that know nothing about any model, and
``_internals`` the model machinery built on them. Imports run downward
only.

.. autosummary::
   :toctree: api/generated
   :recursive:
   :nosignatures:

   cultivars_engine._core
   cultivars_engine._internals
