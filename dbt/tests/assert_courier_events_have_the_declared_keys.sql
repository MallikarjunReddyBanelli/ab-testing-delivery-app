-- Source contract for the courier JSONL files. The source reads them with a pinned `columns`
-- list, and read_json then ignores unknown keys and fills missing ones with NULL: rename
-- courier_id to driver_id upstream and every model still builds, with courier_id NULL in all
-- 179,797 staged events. This test reads the raw objects and compares the keys that are
-- actually present with the columns declared for the source in _sources.yml.
{% set _lineage = source('raw', 'courier_deliveries') %}
{% set declared = [] %}
{% if execute %}
    {% for node in graph.sources.values() %}
        {% if node.source_name == 'raw' and node.name == 'courier_deliveries' %}
            {% for column in node.columns.values() %}
                {% do declared.append(column.name) %}
            {% endfor %}
        {% endif %}
    {% endfor %}
{% endif %}

with landed as (

    -- Same path as the source's external_location in _sources.yml.
    select distinct unnest(json_keys(json)) as key
    from read_json_objects(
        '{{ env_var("RAW_DATA_DIR", "../data/raw") }}/courier_deliveries/*.jsonl'
    )

),

declared as (

    select unnest([{% for name in declared %}'{{ name }}'{% if not loop.last %}, {% endif %}{% endfor %}]::varchar[]) as key

)

select
    coalesce(declared.key, landed.key)  as key,
    landed.key is null                  as missing_from_files,
    declared.key is null                as not_declared
from declared
full outer join landed
    on declared.key = landed.key
where declared.key is null
   or landed.key is null
