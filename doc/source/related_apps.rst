Related Apps
============

These open-source tools use scikit-rf for RF measurements, network analysis,
and simulation. Each project has its own source repository.

scikit-rf projects
------------------

.. container:: sk-app-cards

    .. container:: sk-app-card

        **skrf-apps**

        Desktop tools for taking VNA measurements with Data Grabber, running
        Multiline TRL and NIST Multiline TRL calibrations, plotting Touchstone
        data, and exporting networks to spreadsheets.

        `skrf-apps source <https://github.com/scikit-rf/skrf-apps>`__ (MIT)

    .. container:: sk-app-card

        **dash-apps**

        Plotly Dash tools for time-gating networks with Time Gate and viewing
        network parameters with Viewer.

        `dash-apps source and screenshots <https://github.com/scikit-rf/dash-apps#readme>`__
        (BSD-3-Clause)

Other projects
--------------

.. container:: sk-app-cards

    .. container:: sk-app-card

        **PyAEDT**

        Python interface to Ansys Electronics Desktop. Its
        `TouchstoneData class <https://aedt.docs.pyansys.com/version/stable/API/visualization/advanced.html#touchstone>`__
        uses scikit-rf to post-process Touchstone data.

        `PyAEDT source <https://github.com/ansys/pyaedt>`__ (MIT)

    .. container:: sk-app-card

        **PyBERT**

        Graphical serial-link bit error rate simulator that uses scikit-rf
        for channel modeling with S-parameters.

        `PyBERT source <https://github.com/capn-freako/PyBERT>`__ (BSD-3-Clause)

To add an open-source tool that uses or works with scikit-rf, please
:doc:`send a pull request <contributing/index>` with a link to the project
and a short description of the integration.
