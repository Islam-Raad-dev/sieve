import PropTypes from 'prop-types';

/** Consistent workflow page intro. */
export function PageHeading({ step, title, description }) {
  const stepNumber = step.replace('Step ', '').padStart(2, '0');

  return (
    <header className="page-heading">
      <div>
        <p className="page-heading-step">{step}</p>
        <h1>{title}</h1>
        <p className="page-heading-description">{description}</p>
      </div>
      <span className="page-heading-mark" aria-hidden="true">
        {stepNumber}
      </span>
    </header>
  );
}

PageHeading.propTypes = {
  step: PropTypes.string.isRequired,
  title: PropTypes.string.isRequired,
  description: PropTypes.string.isRequired,
};
