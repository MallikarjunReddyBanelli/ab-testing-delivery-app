{#
    Generic test: no two rows share the same values of `columns`. For models whose grain is a
    compound key, where `unique` on one column would test the wrong thing. Kept in-repo for
    the same reason as expression_is_true: the project uses no dbt packages.
#}
{% test unique_combination(model, columns) %}

select
    {{ columns | join(', ') }},
    count(*) as n_rows
from {{ model }}
group by {{ columns | join(', ') }}
having count(*) > 1

{% endtest %}
