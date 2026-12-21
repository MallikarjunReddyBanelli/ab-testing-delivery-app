{#
    Source contract for a Parquet file: the columns and types the file has must be exactly the
    ones declared under `columns:` for that source in _sources.yml.

    dbt does not check declared source columns, and every staging model casts what it reads, so
    without this an upstream change shows up late (a binder error in some model) or never (an
    extra column, or a type that still casts). The test returns one row per column that is
    missing, undeclared or of a different type.

    Arguments name the source because a generic test only receives its relation.
#}
{% test landed_schema_matches(model, source_name, table_name) %}

{% set declared = [] %}
{% if execute %}
    {% for node in graph.sources.values() %}
        {% if node.source_name == source_name and node.name == table_name %}
            {% for column in node.columns.values() %}
                {% do declared.append(column) %}
            {% endfor %}
        {% endif %}
    {% endfor %}
    {% if declared | length == 0 %}
        {{ exceptions.raise_compiler_error(
            "landed_schema_matches: no columns declared for source " ~ source_name ~ "." ~ table_name
        ) }}
    {% endif %}
{% endif %}

with declared as (

    {% for column in declared %}
    select '{{ column.name }}' as column_name, upper('{{ column.data_type }}') as column_type
    {% if not loop.last %}union all{% endif %}
    {% else %}
    select null as column_name, null as column_type where false
    {% endfor %}

),

landed as (

    select column_name, column_type
    from (describe select * from {{ model }})

)

select
    coalesce(declared.column_name, landed.column_name)  as column_name,
    declared.column_type                                as declared_type,
    landed.column_type                                  as landed_type
from declared
full outer join landed
    on declared.column_name = landed.column_name
where declared.column_type is distinct from landed.column_type

{% endtest %}
