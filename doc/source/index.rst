.. _home:

==================================================
scikit-rf *— Object Oriented RF Engineering*
==================================================

.. image:: _static/scikit-rf-title-flat.svg
    :alt: scikit-rf: Object Oriented RF Engineering
    :class: sk-title sk-light-only

.. image:: _static/scikit-rf-title-flat_dark.svg
    :alt: scikit-rf: Object Oriented RF Engineering
    :class: sk-title sk-dark-only

**scikit-rf** (aka `skrf`) is an Open Source, BSD-licensed package for RF/Microwave engineering implemented
in the Python programming language. It provides a modern, object-oriented library for network analysis and
calibration which is both flexible and scalable.

.. raw:: html

    <p class="sk-matrix-chat">
      <svg role="img" aria-hidden="true" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path fill="currentColor" d="M.632.55v22.9H2.28V24H0V0h2.28v.55zm7.043 7.26v1.157h.033c.309-.443.683-.784 1.117-1.024.433-.245.936-.365 1.5-.365.54 0 1.033.107 1.481.314.448.208.785.582 1.02 1.108.254-.374.6-.706 1.034-.992.434-.287.95-.43 1.546-.43.453 0 .872.056 1.26.167.388.11.716.286.993.53.276.245.489.559.646.951.152.392.23.863.23 1.417v5.728h-2.349V11.52c0-.286-.01-.559-.032-.812a1.755 1.755 0 0 0-.18-.66 1.106 1.106 0 0 0-.438-.448c-.194-.11-.457-.166-.785-.166-.332 0-.6.064-.803.189a1.38 1.38 0 0 0-.48.499 1.946 1.946 0 0 0-.231.696 5.56 5.56 0 0 0-.06.785v4.768h-2.35v-4.8c0-.254-.004-.503-.018-.752a2.074 2.074 0 0 0-.143-.688 1.052 1.052 0 0 0-.415-.503c-.194-.125-.476-.19-.854-.19-.111 0-.259.024-.439.074-.18.051-.36.143-.53.282-.171.138-.319.337-.439.595-.12.259-.18.6-.18 1.02v4.966H5.46V7.81zm15.693 15.64V.55H21.72V0H24v24h-2.28v-.55z"/></svg>
      <span>Join us on <a href="https://app.element.io/#/room/#scikit-rf:matrix.org">Matrix chat</a>!</span>
    </p>

Getting Started
---------------

.. container:: sk-side-by-side

    .. container::

        Plot touchstone data on a smith chart, in **3 lines**.

        .. code-block:: python

            import skrf as rf
            ntwk = rf.Network('ring slot.s2p')
            ntwk.plot_s_smith()

        Install it from `pip <https://pypi.org/project/scikit-rf/>`__ or `conda-forge <https://anaconda.org/conda-forge/scikit-rf>`__,
        as described in :doc:`tutorials/Installation`.

        .. code-block:: shell

            python -m pip install scikit-rf
            conda install -c conda-forge scikit-rf

    .. image:: _static/smith_chart.svg
        :alt: S-parameters of the ring slot on a Smith chart

:doc:`Some Examples <examples/index>`
-------------------------------------

.. nblinkgallery::

    examples/plotting/Modeling RG-58
    examples/metrology/Multiline TRL
    examples/vectorfitting/vectorfitting_ex1_ringslot
    examples/circuit/Wilkinson Power Splitter
    examples/matching/Impedance Matching
    examples/networktheory/Time Domain
    examples/networktheory/Renormalizing S-parameters
    examples/networktheory/Properties of Rectangular Waveguides

Features
--------

.. rst-class:: sk-features

* Microwave Network Operations:

  * Read/Write touchstone (.s2p, s?p) files
  * Arithmetic operations on scattering parameters
  * Cascade/De-embed 2-port networks
  * Frequency and port slicing and concatenation.
  * Connect n-port networks
  * s/z/y/abcd/t - parameter conversion

* Plotting abilities:

  * Rectangular Plots (dB, mag, Phase, group delay)
  * Smith Chart
  * Automated Uncertainty bounds

* Metrology and Offline Calibration:

  * One-Port: SOL, Least Squares, SDDL
  * Two-Port: TRL, Multiline TRL, SOLT, Unknown Thru, 8/16-Term
  * Partial : Enhanced Response, One-Port Two-Path

* Sets of Networks:

  * Statistical properties of NetworkSets
  * Methods to sort and visualize set behavior

* Circuit builder

* Transmission Line Physics:

  * Coax, CPW, Freespace, RectangularWaveguide, DistributedCircuit

Questions or comments? Ask the Community
----------------------------------------

* `LinkedIn scikit-rf Users Group <https://www.linkedin.com/groups/12462155/>`_: User group to ask and answer questions and to received scikit-rf announcements.
* Chat: scikit-rf has a channel on `Matrix <https://app.element.io/#/room/#scikit-rf:matrix.org>`_
* `Suggestion box <https://docs.google.com/forms/d/e/1FAIpQLSfkSNy8KzoHwdDxYGCmHHiA3GsHgN6zKTFI2NrcUR29U7Xx6A/viewform?usp=sf_link>`_: if you would like to suggest a feature/topic for consideration (optionally anonymous).

If you use scikit-rf, see :doc:`citations_ack/acknowledging`.

.. toctree::
    :caption: Getting started
    :hidden:

    Overview <self>
    tutorials/Installation
    tutorials/Introduction

.. toctree::
    :caption: User guide
    :hidden:

    tutorials/index
    examples/index

.. toctree::
    :caption: Reference
    :hidden:

    skrf/index
    glossary

.. toctree::
    :caption: Project
    :hidden:

    Contributing <contributing/index>
    Citing scikit-rf <citations_ack/acknowledging>
    scikit-rf Citations <citations_ack/citations>
    about
    related_apps
    users
    license
