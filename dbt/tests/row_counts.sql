{% for model, input in [
    ('stg_train_features', 'train_features'),
    ('stg_train_labels', 'train_labels'),
    ('stg_test_features', 'test_features'),
    ('train', 'train_features'),
    ('test_features', 'test_features')
] %}
select '{{ model }}' as model_name
where (select count(*) from {{ ref(model) }})
   <> (select count(*) from {{ source('raw', input) }})
{% if not loop.last %}union all{% endif %}
{% endfor %}
