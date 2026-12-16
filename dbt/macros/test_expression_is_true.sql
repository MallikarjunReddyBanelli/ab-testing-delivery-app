{#
    Generic test: every row must satisfy `expression`. Kept in-repo (instead of dbt_utils)
    so the project has zero package dependencies and builds fully offline. `column_name` is
    accepted so the test can be attached to a column as well as to a model.
#}
{% test expression_is_true(model, expression, column_name=none) %}

select *
from {{ model }}
where not ({{ expression }})

{% endtest %}
