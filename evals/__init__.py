"""CascadeGate eval harness.

Everything in this package runs offline against deterministic mock or
synthetic providers. CI must never call paid APIs, and any number this
harness produces from mocks is labelled synthetic with dataset version,
size, and date attached.
"""
