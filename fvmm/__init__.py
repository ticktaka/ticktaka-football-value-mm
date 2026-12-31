"""fvmm: market making on appraised football player values.

Modules
- features, trees, feed: the fair-value model (what the next published valuation will be) and how a maker consumes it;
- quoting: the quoting model (belief, price center, inventory skew, ladder, order replacement);
- sim: offline simulators (a random-walk stress test and a multi-style market of several makers);
- live: a post-only, single-account maker and a REST adapter;
- predict, train: hourly predictions from public data, and model training on your own data.
"""

__version__ = "0.1.0"
