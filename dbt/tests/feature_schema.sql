-- An explicit projection can hide extra raw fields. Check both boundaries.
with raw_difference as (
    select column_name
    from (describe {{ source('raw', 'train_features') }}) a
    full join (describe {{ source('raw', 'test_features') }}) b using (column_name)
    where a.column_type is distinct from b.column_type
),
output_difference as (
    select column_name
    from (describe select * exclude (status_group) from {{ ref('train') }}) a
    full join (describe {{ ref('test_features') }}) b using (column_name)
    where a.column_type is distinct from b.column_type
)
select * from raw_difference
union all
select * from output_difference
