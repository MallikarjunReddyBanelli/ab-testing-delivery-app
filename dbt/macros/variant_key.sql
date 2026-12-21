{#
    The key facts join to dim_experiment_variants on: `<experiment_id>:<variant>`. A readable
    natural key instead of a hash, because there are two variants and analysts filter on it by
    hand. Built here and nowhere else, so the dimension and the facts cannot drift apart.
#}
{% macro variant_key(experiment_id, variant) -%}
    {{ experiment_id }} || ':' || {{ variant }}
{%- endmacro %}
