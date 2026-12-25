{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

{% set own_attributes = [] %}
{% for item in all_attributes if not item.startswith("__") and item not in inherited_members and item not in ("_abc_impl", "_is_protocol", "_is_runtime_protocol") %}
{% set _ = own_attributes.append(item) %}
{% endfor %}
{% set own_methods = [] %}
{% for item in all_methods if not item.startswith("__") and item not in inherited_members %}
{% set _ = own_methods.append(item) %}
{% endfor %}
.. autoclass:: {{ objname }}
   :show-inheritance:

{% if own_attributes %}
Attributes
----------

.. autosummary::
{% for item in own_attributes %}
   ~{{ objname }}.{{ item }}
{%- endfor %}
{% endif %}

{% if own_methods %}
Methods
-------

.. autosummary::
{% for item in own_methods %}
   ~{{ objname }}.{{ item }}
{%- endfor %}
{% endif %}

{% if own_attributes or own_methods %}
Details
-------
{% for item in own_attributes %}
.. autoattribute:: {{ objname }}.{{ item }}
{% endfor %}
{% for item in own_methods %}
.. automethod:: {{ objname }}.{{ item }}
{% endfor %}
{% endif %}
